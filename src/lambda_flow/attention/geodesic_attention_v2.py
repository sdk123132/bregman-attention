"""Λ-Flow v2 优化注意力 — 同级兼容 GeodesicAttention 接口。

优化：
- rsqrt 替代 sqrt + 两次除法
- 因果掩码预注册为 buffer
- 可选 SDPA (FlashAttention) 后端
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GeodesicAttentionV2(nn.Module):
    """v2 优化版测地线注意力。

    兼容原 GeodesicAttention 接口（Conv1D + g_diag 加权）。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lambda_scale: float = 0.01,
        use_sdpa: bool = True,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lambda_scale = lambda_scale
        self.use_sdpa = use_sdpa and hasattr(F, "scaled_dot_product_attention")

        from transformers.pytorch_utils import Conv1D
        self.c_attn = Conv1D(3 * dim, dim)
        self.c_proj = Conv1D(dim, dim)

        # 预注册因果掩码
        causal = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        g_diag: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape

        qkv = self.c_attn(x)
        q, k, v = qkv.split(D, dim=2)

        # g_diag 加权 — rsqrt 替代 sqrt + 两次除法
        g_diag_h = g_diag.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        g_rsqrt = torch.rsqrt(g_diag_h + 1e-8)

        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        q = q * g_rsqrt
        k = k * g_rsqrt

        if self.use_sdpa and mask is None:
            # FlashAttention 后端 — is_causal=True 已足够，无需重复传 attn_mask/scale
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=0.0,
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            if mask is None:
                mask = self.causal_mask[:S, :S]
                mask = mask.unsqueeze(0).unsqueeze(0)

            if mask is not None:
                scores = scores.masked_fill(mask, float("-inf"))

            attn = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        return self.c_proj(attn_out)


def copy_gpt2_weights_v2(geo_attn: GeodesicAttentionV2, gpt2_attn) -> None:
    """复制 GPT-2 注意力权重。"""
    with torch.no_grad():
        geo_attn.c_attn.weight.copy_(gpt2_attn.c_attn.weight)
        if hasattr(gpt2_attn.c_attn, "bias") and gpt2_attn.c_attn.bias is not None:
            geo_attn.c_attn.bias.copy_(gpt2_attn.c_attn.bias)
        geo_attn.c_proj.weight.copy_(gpt2_attn.c_proj.weight)
        if hasattr(gpt2_attn.c_proj, "bias") and gpt2_attn.c_proj.bias is not None:
            geo_attn.c_proj.bias.copy_(gpt2_attn.c_proj.bias)
