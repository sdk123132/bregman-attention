"""LambdaTransformer v2 — 条件化 g_diags 收集 + 选择性 checkpointing。

v3 优化：
- return_g_diag=False 时跳过 all_g_diags/all_log_vars 的 stack（节省 ~38MB + 分配时间）
- 选择性 checkpointing：仅后半层启用
- 训练时跳过 mu_head 计算（return_mu=False）
"""
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from transformers import GPT2Config

from lambda_flow.core.base import LambdaModel
from lambda_flow.attention.geodesic_attention_v2 import GeodesicAttentionV2, copy_gpt2_weights_v2
from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor


class LambdaTransformerBlockV2(nn.Module):
    """v2 Lambda-Transformer 层 — 与 v1 接口兼容。"""

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        predictor_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        dim = config.n_embd
        self.lambda_scale = lambda_scale

        self.attn = GeodesicAttentionV2(dim, config.n_head, lambda_scale)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * dim, dim),
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        if lambda_scale > 0:
            self.metric_predictor = DiagonalMetricPredictor(
                dim, hidden_dim=predictor_hidden_dim, lambda_scale=lambda_scale
            )
        else:
            self.metric_predictor = None

    def forward(self, h: torch.Tensor, z: int = 0, use_checkpoint: bool = False,
                return_full: bool = True):
        use_ckpt = use_checkpoint and self.training

        if use_ckpt:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._forward_impl, h, return_full, use_reentrant=False)
        return self._forward_impl(h, return_full)

    def _forward_impl(self, h: torch.Tensor, return_full: bool = True):
        if self.metric_predictor is not None:
            g_diag, mu, log_var, sigma_sq = self.metric_predictor(h, return_mu=return_full)
        else:
            g_diag = torch.ones_like(h)
            mu = h
            log_var = -5.0 * torch.ones_like(h)
            sigma_sq = torch.zeros_like(h)

        h_norm = self.ln1(h)
        attn_out = self.attn(h_norm, g_diag)
        h_res = h + attn_out
        h_next = h_res + self.ffn(self.ln2(h_res))

        return h_next, g_diag, mu, log_var


class LambdaTransformerV2(LambdaModel):
    """v2 Lambda-Transformer — 条件化 g_diags + 选择性 checkpointing。

    return_g_diag=False 时不收集度量，大幅节省训练显存和时间。
    """

    def __init__(
        self,
        config: GPT2Config,
        lambda_scale: float = 0.01,
        selective_ckpt_from: int = 6,
    ):
        super().__init__()
        self.lambda_scale = lambda_scale
        self.num_layers = config.n_layer
        self.selective_ckpt_from = selective_ckpt_from

        from transformers import GPT2LMHeadModel
        gpt2 = GPT2LMHeadModel(config)
        self.wte = gpt2.transformer.wte
        self.wpe = gpt2.transformer.wpe
        self.ln_f = gpt2.transformer.ln_f
        self.lm_head = gpt2.lm_head

        self.blocks = nn.ModuleList()
        for i in range(config.n_layer):
            block = LambdaTransformerBlockV2(config, lambda_scale)
            gpt2_block = gpt2.transformer.h[i]
            copy_gpt2_weights_v2(block.attn, gpt2_block.attn)
            block.ffn[0].weight.data.copy_(gpt2_block.mlp.c_fc.weight.data)
            block.ffn[0].bias.data.copy_(gpt2_block.mlp.c_fc.bias.data)
            block.ffn[2].weight.data.copy_(gpt2_block.mlp.c_proj.weight.data)
            block.ffn[2].bias.data.copy_(gpt2_block.mlp.c_proj.bias.data)
            block.ln1.weight.data.copy_(gpt2_block.ln_1.weight.data)
            block.ln1.bias.data.copy_(gpt2_block.ln_1.bias.data)
            block.ln2.weight.data.copy_(gpt2_block.ln_2.weight.data)
            block.ln2.bias.data.copy_(gpt2_block.ln_2.bias.data)
            self.blocks.append(block)

        del gpt2
        self._freeze_backbone()

    def _freeze_backbone(self):
        for p in self.wte.parameters(): p.requires_grad = False
        for p in self.wpe.parameters(): p.requires_grad = False
        for p in self.ln_f.parameters(): p.requires_grad = False
        for p in self.lm_head.parameters(): p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_g_diag: bool = False,
    ) -> Dict[str, Any]:
        B, S = input_ids.shape
        device = input_ids.device

        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        h = self.wte(input_ids) + self.wpe(pos_ids)

        # 条件化存储：仅在需要时收集
        g_diags_list = [] if return_g_diag else None
        log_vars_list = [] if return_g_diag else None

        for z, block in enumerate(self.blocks):
            use_ckpt = self.training and z >= self.selective_ckpt_from
            h, g_d, mu, lv = block(h, z, use_checkpoint=use_ckpt,
                                   return_full=return_g_diag)

            if return_g_diag:
                g_diags_list.append(g_d)
                log_vars_list.append(lv)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

        result = {"loss": loss, "logits": logits}

        if return_g_diag and g_diags_list:
            result["g_diags"] = torch.stack(g_diags_list)
            result["log_vars"] = torch.stack(log_vars_list)
        else:
            result["g_diags"] = None
            result["log_vars"] = None

        return result

    def get_metric_tensor(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.forward(input_ids, return_g_diag=True)
        return out["g_diags"]

    def get_uncertainty(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.forward(input_ids, return_g_diag=True)
        return out["log_vars"]
