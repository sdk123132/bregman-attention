"""LambdaFlow Lambda-Transformer 模型实现。

v3: 训练时不强制收集 g_diags/log_vars，减少显存开销。
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Config

from lambda_flow.core.base import LambdaBlock, LambdaModel
from lambda_flow.attention.geodesic_attention import GeodesicAttention, copy_gpt2_attention_weights
from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor


class LambdaTransformerBlock(LambdaBlock):
    """Lambda-Transformer 层。

    残差连接 v0.4 修正：
    ``h_residual = h + attn_out``，
    ``h_next = h_residual + ffn_out``（不是 ``h + ffn_out``）。
    """

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        use_cgl: bool = False,
        has_predictor: bool = True,
        predictor_hidden_dim: int = None,
    ):
        super().__init__()
        self.lambda_scale = lambda_scale
        self.use_cgl = use_cgl
        self.has_predictor = has_predictor
        dim = config.n_embd

        self.attn = GeodesicAttention(dim, config.n_head, lambda_scale)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        if has_predictor and lambda_scale > 0:
            self.metric_predictor = DiagonalMetricPredictor(dim, hidden_dim=predictor_hidden_dim, lambda_scale=lambda_scale)
        else:
            self.metric_predictor = None

        if use_cgl:
            self.alpha = nn.Parameter(torch.tensor(0.1))
            self.beta = nn.Parameter(torch.tensor(0.01))
        else:
            self.alpha = self.beta = None

    def cgl_reaction(self, h: torch.Tensor) -> torch.Tensor:
        """CGL 反应项：``α·h - β·mean(h²)·h``（逐维 mean 归一化，防止数值爆炸）。"""
        h_sq = h ** 2
        h_norm_sq = h_sq.mean(dim=-1, keepdim=True)  # 均值 ~1.0，比 sum 安全
        return self.alpha * h - self.beta * h_norm_sq * h

    def forward(self, h: torch.Tensor, z: int, dz: float = 1.0,
                use_checkpoint: bool = False, return_full: bool = True) -> tuple:
        """
        Args:
            h: 当前隐状态 ``[B, S, D]``。
            z: 层索引（当前未使用，保留接口一致性）。
            dz: 离散化步长。
            use_checkpoint: 是否使用 gradient checkpointing。
            return_full: 是否返回 (g_diag, mu, log_var)；训练时传 False。

        Returns:
            元组，长度取决于 return_full。
        """
        if use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._forward_impl, h, z, dz, return_full, use_reentrant=False)
        else:
            return self._forward_impl(h, z, dz, return_full)

    def _forward_impl(self, h: torch.Tensor, z: int, dz: float = 1.0,
                      return_full: bool = True) -> tuple:
        """实际前向计算（供 checkpoint 调用）。"""
        # 1. 预测对角度量
        if self.metric_predictor is not None:
            g_diag, mu_pred, log_var, sigma_sq = self.metric_predictor(h, return_mu=return_full)
        else:
            B, S, D = h.shape
            g_diag = torch.ones_like(h)
            mu_pred = log_var = torch.zeros_like(h) if return_full else (None, None)

        # 2. 测地线注意力
        h_norm = self.ln1(h)
        attn_out = self.attn(h_norm, g_diag)

        # 3. FFN + CGL + 残差
        h_residual = h + attn_out
        ffn_out = self.ffn(self.ln2(h_residual))

        if self.use_cgl:
            cgl_out = self.cgl_reaction(h)
            h_next = h_residual + dz * (ffn_out + cgl_out)
        else:
            h_next = h_residual + dz * ffn_out

        if return_full:
            return h_next, g_diag, mu_pred, log_var
        return h_next, g_diag


class LambdaTransformer(LambdaModel):
    """Lambda-Transformer 阶段1 MVP。

    默认使用 12 个独立 Lambda 块（从 GPT-2 逐层复制权重）。
    ``lambda=0`` 时，所有块 ``g_diag=1``，严格等价于标准 GPT-2。
    """

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        num_layers: int = 12,
        use_cgl: bool = False,
        shared_weights: bool = False,
        pretrained_name: str = "gpt2",
        predictor_hidden_dim: int = None,
        predictor_layers: set = None,
    ):
        super().__init__()
        self.config = config
        self.lambda_scale = lambda_scale
        self.num_layers = num_layers
        self.shared_weights = shared_weights

        gpt2 = GPT2LMHeadModel.from_pretrained(pretrained_name, local_files_only=True)
        self.wte = gpt2.transformer.wte
        self.wpe = gpt2.transformer.wpe
        self.ln_f = gpt2.transformer.ln_f
        self.lm_head = gpt2.lm_head

        if predictor_layers is None:
            predictor_layers = set(range(num_layers))
        self.predictor_layers = predictor_layers

        if shared_weights:
            i = 0
            has_pred = (lambda_scale > 0) and (i in predictor_layers)
            block = LambdaTransformerBlock(
                config, lambda_scale, use_cgl,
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
                block = LambdaTransformerBlock(
                    config, lambda_scale, use_cgl,
                    has_predictor=has_pred,
                    predictor_hidden_dim=predictor_hidden_dim,
                )
                gpt2_block = gpt2.transformer.h[i]
                self._copy_block_weights(block, gpt2_block)
                self.lambda_blocks.append(block)

        for p in [self.wte, self.wpe]:
            p.requires_grad = False
        for p in self.ln_f.parameters():
            p.requires_grad = True

    def _copy_block_weights(self, lambda_block: LambdaTransformerBlock, gpt2_block) -> None:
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
        return_g_diag: bool = False,
        return_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            input_ids: 输入 token IDs ``[B, S]``。
            labels: 标签 token IDs ``[B, S]``（已偏移一位）。
            return_g_diag: 是否返回 ``g_diag``（训练时默认 False）。
            return_hidden_states: 是否返回逐层隐藏状态。

        Returns:
            字典，包含 ``loss``、``logits``、``g_diags``、``log_vars``。
            训练时不收集 g_diags/log_vars 的显存开销。
        """
        B, S = input_ids.shape
        device = input_ids.device
        position_ids = torch.arange(0, S, dtype=torch.long, device=device).unsqueeze(0)

        h = self.wte(input_ids) + self.wpe(position_ids)

        all_g_diags = [] if return_g_diag else None
        all_log_vars = [] if return_g_diag else None
        all_hidden_states = [h] if return_hidden_states else None

        for z in range(self.num_layers):
            block = self.lambda_blocks[0] if self.shared_weights else self.lambda_blocks[z]
            # 训练时只返回 h_next, g_diag；eval/OOD 时返回全部
            result = block(h, z, dz=1.0,
                          use_checkpoint=self.training,
                          return_full=return_g_diag)
            if return_g_diag:
                h, g_diag, mu_pred, log_var = result
                all_g_diags.append(g_diag)
                all_log_vars.append(log_var)
            else:
                h, g_diag = result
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
            "g_diags": torch.stack(all_g_diags) if return_g_diag and all_g_diags else None,
            "log_vars": torch.stack(all_log_vars) if return_g_diag and all_log_vars else None,
            "hidden_states": torch.stack(all_hidden_states) if return_hidden_states and all_hidden_states else None,
        }

    @torch.no_grad()
    def get_metric_tensor(self, input_ids: torch.Tensor) -> torch.Tensor:
        """返回 ``g_diags``，形状 ``[L, B, S, D]``。"""
        outputs = self.forward(input_ids, return_g_diag=True)
        return outputs["g_diags"]

    @torch.no_grad()
    def get_uncertainty(self, input_ids: torch.Tensor) -> torch.Tensor:
        """返回 ``log_vars``，形状 ``[L, B, S, D]``。"""
        outputs = self.forward(input_ids, return_g_diag=True)
        return outputs["log_vars"]

    @torch.no_grad()
    def compare_attention_to_standard(self, input_ids: torch.Tensor, layer_idx: int = 0) -> tuple:
        """调试：对比 logits 与标准 GPT-2 的差异。

        ``lambda=0`` 时差异应 ``< 1e-5``。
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
