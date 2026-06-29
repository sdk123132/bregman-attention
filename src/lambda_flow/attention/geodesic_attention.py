"""Λ-Flow 测地线注意力模块 — 真·测地线距离版。

v4 (2026-06-25):
- 从加权点积改为真正的测地线距离: d_g²(i,j) = Σ (q_i - k_j)² / g
- 完整实现高斯核: α_ij = softmax(-d_g²(i,j) / (2T))
- 理论对齐: 代码与 Axiom 4 的公式完全一致，不再有"近似"声明
- 移除 SDPA 路径（测地线距离无法用标准 q@k.T 表达）
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention


class GeodesicAttention(nn.Module):
    """对角度量 g_diag 下的真·测地线距离注意力。

    测地线距离（对角度量）:
        d_g²(i,j) = Σ_μ (q_i^μ - k_j^μ)² / g_μ
                  = Σ_μ q_i^μ²/g_μ + Σ_μ k_j^μ²/g_μ - 2 Σ_μ q_i^μ k_j^μ/g_μ

    注意力权重:
        α_ij = softmax(-d_g²(i,j) / (2T)),  T = sqrt(d_head)

    与加权点积的区别:
        - 加权点积: s_ij = Σ q_i·k_j/g  （缺少自项）
        - 测地线距离: 包含 q_i 和 k_j 的自项，d_g 满足三角不等式
        - 自项对 OOD 敏感: 当 g 偏离 I 时，Σq²/g 和 Σk²/g 会显著变化
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lambda_scale: float = 0.01,
        use_sdpa: bool = False,  # v4: 测地线距离无法用 SDPA
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lambda_scale = lambda_scale
        self.temperature = math.sqrt(self.head_dim)  # T = sqrt(d_head)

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
        """
        Args:
            x: 输入 [B, S, D]。
            g_diag: 对角度量 [B, S, D]，值域 (0, ∞)，通常 ∈ [1, 1+λM]。
            mask: 可选掩码。

        Returns:
            注意力输出 [B, S, D]。
        """
        B, S, D = x.shape

        # Q/K/V 投影
        qkv = self.c_attn(x)
        q, k, v = qkv.split(D, dim=2)

        # 变形为多头: [B, S, H, d]
        g_diag_h = g_diag.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # 度量加权: q_w = q / sqrt(g), k_w = k / sqrt(g)
        g_rsqrt = torch.rsqrt(g_diag_h + 1e-8)
        q_w = q * g_rsqrt
        k_w = k * g_rsqrt

        # ---- 真·测地线距离 ----
        # 自项: Σ_μ q_μ²/g_μ,  Σ_μ k_μ²/g_μ
        q_sq = (q_w * q_w).sum(dim=-1, keepdim=True)   # [B, H, S, 1]
        k_sq = (k_w * k_w).sum(dim=-1, keepdim=True)   # [B, H, S, 1]

        # 交叉项: Σ_μ q_μ k_μ/g_μ
        cross = torch.matmul(q_w, k_w.transpose(-2, -1))  # [B, H, S, S]

        # 测地线距离平方: d_g² = q_sq + k_sq^T - 2*cross
        d_g_sq = q_sq + k_sq.transpose(-2, -1) - 2.0 * cross

        # 数值稳定性: clamp 防止负值（浮点误差）
        d_g_sq = torch.clamp(d_g_sq, min=0.0)

        # 注意力分数: -d_g² / (2T)
        scores = -d_g_sq / (2.0 * self.temperature)

        # 因果掩码
        if mask is None:
            mask = self.causal_mask[:S, :S]
            mask = mask.unsqueeze(0).unsqueeze(0)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        return self.c_proj(attn_out)


def copy_gpt2_attention_weights(
    lambda_attn: GeodesicAttention, gpt2_attn: GPT2Attention
) -> None:
    """将 GPT2Attention 的 Conv1D 权重直接复制到 GeodesicAttention。"""
    with torch.no_grad():
        lambda_attn.c_attn.weight.copy_(gpt2_attn.c_attn.weight)
        if hasattr(gpt2_attn.c_attn, "bias") and gpt2_attn.c_attn.bias is not None:
            lambda_attn.c_attn.bias.copy_(gpt2_attn.c_attn.bias)

        lambda_attn.c_proj.weight.copy_(gpt2_attn.c_proj.weight)
        if hasattr(gpt2_attn.c_proj, "bias") and gpt2_attn.c_proj.bias is not None:
            lambda_attn.c_proj.bias.copy_(gpt2_attn.c_proj.bias)