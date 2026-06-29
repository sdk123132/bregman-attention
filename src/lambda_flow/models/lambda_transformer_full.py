"""Λ-Flow 完整度量 Lambda-Transformer 模型。

核心创新：
    - 使用非对角度量 g = I + λ diag(σ²) + λ V V^T
    - 产生真正的曲率效应（Γ ≠ 0, R ≠ 0）
    - 严格等价于标准 Transformer（λ=0 时）

数学基础：
    - 低秩分解：g = A + λ V V^T，其中 A = I + λ diag(σ²)
    - Woodbury 公式：g^{-1} = A^{-1} - A^{-1} V (I/λ + V^T A^{-1} V)^{-1} V^T A^{-1}
    - 度量加权距离：d²(q,k) = (q-k)^T g^{-1} (q-k)

与对角度量模型的区别：
    - 对角度量：κ = 0（平直空间），只能缩放各维度
    - 完整度量：κ ≠ 0（弯曲流形），可以捕获维度间相关性
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Config

from lambda_flow.core.base import LambdaBlock, LambdaModel
from lambda_flow.attention.metric_weighted_attention import (
    FullMetricWeightedAttention,
    copy_gpt2_attention_weights,
)
from lambda_flow.metric.full_metric_predictor import FullMetricPredictor


class FullMetricLambdaTransformerBlock(LambdaBlock):
    """完整度量 Lambda-Transformer 层。

    前向传播：
        1. 预测度量参数 (σ²_base, V)
        2. 构造完整度量 g = I + λ diag(σ²) + λ V V^T
        3. 计算度量加权注意力
        4. FFN + 残差连接

    Args:
        config: GPT-2 配置
        lambda_scale: λ 耦合系数
        rank: 低秩 r（用于度量预测器）
        use_cgl: 是否使用 CGL 反应项
        has_predictor: 是否有度量预测器
        predictor_hidden_dim: 预测器隐藏维度
    """

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        rank: int = 16,
        use_cgl: bool = False,
        has_predictor: bool = True,
        predictor_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.lambda_scale = lambda_scale
        self.rank = rank
        self.use_cgl = use_cgl
        self.has_predictor = has_predictor
        dim = config.n_embd

        # 度量加权注意力
        self.attn = FullMetricWeightedAttention(
            dim, config.n_head, lambda_scale, rank
        )

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )

        # LayerNorm
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        # 度量预测器
        if has_predictor and lambda_scale > 0:
            self.metric_predictor = FullMetricPredictor(
                dim, rank, predictor_hidden_dim, lambda_scale=lambda_scale
            )
        else:
            self.metric_predictor = None

        # CGL 反应项（可选）
        if use_cgl:
            self.alpha = nn.Parameter(torch.tensor(0.1))
            self.beta = nn.Parameter(torch.tensor(0.01))
        else:
            self.alpha = self.beta = None

    def cgl_reaction(self, h: torch.Tensor) -> torch.Tensor:
        """CGL 反应项：α·h - β·mean(h²)·h。"""
        h_sq = h ** 2
        h_norm_sq = h_sq.mean(dim=-1, keepdim=True)
        return self.alpha * h - self.beta * h_norm_sq * h

    def forward(
        self,
        h: torch.Tensor,
        z: int,
        dz: float = 1.0,
        use_checkpoint: bool = False,
        return_full: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            h: 当前隐状态 [B, S, D]
            z: 层索引
            dz: 离散化步长
            use_checkpoint: 是否使用 gradient checkpointing
            return_full: 是否返回完整度量信息

        Returns:
            元组，长度取决于 return_full：
                - return_full=True: (h_next, g_full, sigma_sq_base, V, log_var_base)
                - return_full=False: (h_next, g_full)
        """
        if use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(
                self._forward_impl, h, z, dz, return_full,
                use_reentrant=False
            )
        else:
            return self._forward_impl(h, z, dz, return_full)

    def _forward_impl(
        self,
        h: torch.Tensor,
        z: int,
        dz: float = 1.0,
        return_full: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """实际前向计算。"""
        # 1. 预测度量参数
        if self.metric_predictor is not None:
            g_full, mu_pred, log_var_base, V = self.metric_predictor(
                h, return_mu=return_full
            )
            # 提取 sigma_sq_base
            sigma_sq_base = torch.exp(log_var_base)
        else:
            B, S, D = h.shape
            device = h.device
            g_full = torch.eye(D, device=device).view(1, 1, D, D).expand(B, S, -1, -1)
            sigma_sq_base = torch.zeros(B, S, D, device=device)
            V = torch.zeros(B, S, D, self.rank, device=device)
            log_var_base = None

        # 2. 度量加权注意力
        h_norm = self.ln1(h)
        attn_out = self.attn(h_norm, sigma_sq_base, V)

        # 3. FFN + CGL + 残差
        h_residual = h + attn_out
        ffn_out = self.ffn(self.ln2(h_residual))

        if self.use_cgl:
            cgl_out = self.cgl_reaction(h)
            h_next = h_residual + dz * (ffn_out + cgl_out)
        else:
            h_next = h_residual + dz * ffn_out

        if return_full:
            return h_next, g_full, sigma_sq_base, V, log_var_base
        return h_next, g_full


class FullMetricLambdaTransformer(LambdaModel):
    """完整度量 Lambda-Transformer。

    使用非对角度量 g = I + λ diag(σ²) + λ V V^T，产生真正的曲率效应。

    Args:
        config: GPT-2 配置
        lambda_scale: λ 耦合系数
        rank: 低秩 r
        num_layers: 层数
        use_cgl: 是否使用 CGL 反应项
        shared_weights: 是否共享权重
        pretrained_name: 预训练模型名称
        predictor_hidden_dim: 预测器隐藏维度
        predictor_layers: 哪些层有预测器
    """

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        rank: int = 16,
        num_layers: int = 12,
        use_cgl: bool = False,
        shared_weights: bool = False,
        pretrained_name: str = "gpt2",
        predictor_hidden_dim: Optional[int] = None,
        predictor_layers: Optional[set] = None,
    ):
        super().__init__()
        self.config = config
        self.lambda_scale = lambda_scale
        self.rank = rank
        self.num_layers = num_layers
        self.shared_weights = shared_weights

        # 加载 GPT-2
        gpt2 = GPT2LMHeadModel.from_pretrained(
            pretrained_name, local_files_only=True
        )
        self.wte = gpt2.transformer.wte
        self.wpe = gpt2.transformer.wpe
        self.ln_f = gpt2.transformer.ln_f
        self.lm_head = gpt2.lm_head

        # 预测器层配置
        if predictor_layers is None:
            predictor_layers = set(range(num_layers))
        self.predictor_layers = predictor_layers

        # 创建 Lambda 块
        if shared_weights:
            i = 0
            has_pred = (lambda_scale > 0) and (i in predictor_layers)
            block = FullMetricLambdaTransformerBlock(
                config, lambda_scale, rank, use_cgl,
                has_predictor=has_pred,
                predictor_hidden_dim=predictor_hidden_dim,
            )
            gpt2_block = gpt2.transformer.h[i]
            self._copy_block_weights(block, gpt2_block)
            self.lambda_blocks = nn.ModuleList([block])
        else:
            self.lambda_blocks = nn.ModuleList()
            for i in range(num_layers):
                has_pred = (lambda_scale > 0) and (i in predictor_layers)
                block = FullMetricLambdaTransformerBlock(
                    config, lambda_scale, rank, use_cgl,
                    has_predictor=has_pred,
                    predictor_hidden_dim=predictor_hidden_dim,
                )
                gpt2_block = gpt2.transformer.h[i]
                self._copy_block_weights(block, gpt2_block)
                self.lambda_blocks.append(block)

        # 冻结嵌入层
        for p in [self.wte, self.wpe]:
            p.requires_grad = False
        for p in self.ln_f.parameters():
            p.requires_grad = True

    def _copy_block_weights(
        self,
        lambda_block: FullMetricLambdaTransformerBlock,
        gpt2_block,
    ) -> None:
        """从 GPT-2 块复制权重到 Lambda 块。"""
        with torch.no_grad():
            copy_gpt2_attention_weights(lambda_block.attn, gpt2_block.attn)

            lambda_block.ln1.weight.copy_(gpt2_block.ln_1.weight)
            lambda_block.ln1.bias.copy_(gpt2_block.ln_1.bias)
            lambda_block.ln2.weight.copy_(gpt2_block.ln_2.weight)
            lambda_block.ln2.bias.copy_(gpt2_block.ln_2.bias)

            # Conv1D → Linear 需要转置
            lambda_block.ffn[0].weight.copy_(gpt2_block.mlp.c_fc.weight.T)
            if hasattr(gpt2_block.mlp.c_fc, "bias") and gpt2_block.mlp.c_fc.bias is not None:
                lambda_block.ffn[0].bias.copy_(gpt2_block.mlp.c_fc.bias)

            lambda_block.ffn[2].weight.copy_(gpt2_block.mlp.c_proj.weight.T)
            if hasattr(gpt2_block.mlp.c_proj, "bias") and gpt2_block.mlp.c_proj.bias is not None:
                lambda_block.ffn[2].bias.copy_(gpt2_block.mlp.c_proj.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_g_full: bool = False,
        return_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            input_ids: 输入 token IDs [B, S]
            labels: 标签 token IDs [B, S]
            return_g_full: 是否返回完整度量信息
            return_hidden_states: 是否返回逐层隐藏状态

        Returns:
            字典，包含 loss, logits, g_fulls, sigma_sq_bases, Vs, hidden_states
        """
        B, S = input_ids.shape
        device = input_ids.device
        position_ids = torch.arange(0, S, dtype=torch.long, device=device).unsqueeze(0)

        h = self.wte(input_ids) + self.wpe(position_ids)

        all_g_fulls = [] if return_g_full else None
        all_sigma_sq_bases = [] if return_g_full else None
        all_Vs = [] if return_g_full else None
        all_hidden_states = [h] if return_hidden_states else None

        for z in range(self.num_layers):
            block = (
                self.lambda_blocks[0] if self.shared_weights
                else self.lambda_blocks[z]
            )
            result = block(
                h, z, dz=1.0,
                use_checkpoint=self.training,
                return_full=return_g_full,
            )

            if return_g_full:
                h, g_full, sigma_sq_base, V, log_var_base = result
                all_g_fulls.append(g_full)
                all_sigma_sq_bases.append(sigma_sq_base)
                all_Vs.append(V)
            else:
                h, g_full = result

            if return_hidden_states:
                all_hidden_states.append(h)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

        return {
            "loss": loss,
            "logits": logits,
            "g_fulls": torch.stack(all_g_fulls) if return_g_full and all_g_fulls else None,
            "sigma_sq_bases": torch.stack(all_sigma_sq_bases) if return_g_full and all_sigma_sq_bases else None,
            "Vs": torch.stack(all_Vs) if return_g_full and all_Vs else None,
            "hidden_states": (
                torch.stack(all_hidden_states) if return_hidden_states and all_hidden_states
                else None
            ),
        }

    @torch.no_grad()
    def get_metric_tensor(self, input_ids: torch.Tensor) -> torch.Tensor:
        """返回完整度量 g_full，形状 [L, B, S, D, D]。"""
        outputs = self.forward(input_ids, return_g_full=True)
        return outputs["g_fulls"]

    @torch.no_grad()
    def get_low_rank_factors(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回低秩因子 (sigma_sq_base, V)。"""
        outputs = self.forward(input_ids, return_g_full=True)
        return outputs["sigma_sq_bases"], outputs["Vs"]

    @torch.no_grad()
    def compare_attention_to_standard(
        self,
        input_ids: torch.Tensor,
        layer_idx: int = 0,
    ) -> Tuple[float, float]:
        """调试：对比 logits 与标准 GPT-2 的差异。

        λ=0 时差异应 < 1e-5。
        """
        from transformers import GPT2LMHeadModel

        standard = GPT2LMHeadModel.from_pretrained("gpt2").to(input_ids.device)
        standard.eval()
        self.eval()

        with torch.no_grad():
            out_std = standard(input_ids)
            out_lam = self(input_ids)

        diff = (out_std.logits - out_lam["logits"]).abs().max().item()
        rel_diff = diff / out_std.logits.abs().max().item()

        print(f"[Sanity Check] Max logit diff = {diff:.6e}")
        print(f"[Sanity Check] Relative diff = {rel_diff:.6e}")

        if rel_diff < 1e-5:
            print("[PASS] Lambda-0 is numerically equivalent to standard GPT-2")
        else:
            print(f"[FAIL] Relative diff = {rel_diff:.6e} >= 1e-5")

        return diff, rel_diff
