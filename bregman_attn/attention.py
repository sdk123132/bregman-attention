# bregman_attn/attention.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D
from .psi import ConvexPotential

class BregmanAttention(nn.Module):
    """
    Drop-in replacement for GPT2Attention. Backbone weights (c_attn, c_proj)
    are copied from GPT-2 and frozen by default; only psi is trainable
    unless `train_proj=True`.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        psi_units: int = 256,
        temperature: float | None = None,   # None -> sqrt(d_head)
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.temperature = temperature or math.sqrt(self.head_dim)

        self.c_attn = Conv1D(3 * dim, dim)
        self.c_proj = Conv1D(dim, dim)

        # 一个 psi per layer, head_dim 维, head 之间共享
        self.psi = ConvexPotential(self.head_dim, num_units=psi_units)

        causal = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, x: torch.Tensor, attention_mask=None, **kwargs) -> torch.Tensor:
        B, S, D = x.shape
        H, dh = self.num_heads, self.head_dim

        qkv = self.c_attn(x)                                  # [B, S, 3D]
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, S, H, dh).transpose(1, 2)               # [B, H, S, dh]
        k = k.view(B, S, H, dh).transpose(1, 2)
        v = v.view(B, S, H, dh).transpose(1, 2)

        # a_j = psi(k_j),  b_i = psi(q_i) - <grad psi(q_i), q_i>
        a = self.psi.psi(k)                                   # [B, H, S]
        psi_q = self.psi.psi(q)
        grad_q = self.psi.grad_psi(q)                         # [B, H, S, dh]
        b = psi_q - (grad_q * q).sum(dim=-1)                  # [B, H, S]

        # D[i,j] = a[j] - b[i] - <grad_q[i], k[j]>
        cross = torch.matmul(grad_q, k.transpose(-2, -1))     # [B, H, S, S]
        dist = a.unsqueeze(-2) - b.unsqueeze(-1) - cross         # [B, H, S, S]
        # 反作弊 §8.7: 记录被 clamp 的比例（负数在 clamp 前的占比）
        clamped_frac = (dist < 0).float().mean()
        dist = dist.clamp(min=0.0)
        if clamped_frac > 0.01:
            print(f"[WARN] BregmanAttention clamped_frac = {clamped_frac:.4f} > 1%, psi bug suspected")

        # 保存诊断信号（供 eval_ood 使用）
        self._last_D = dist.detach()  # [B, H, S, S]
        # psi(q) 的 raw 材料
        self._last_psi_q = self.psi.psi(q).detach()  # [B, H, S]
        # trace(H) - d 的 raw 材料
        self._last_hess_trace = self.psi.hess_trace(q).detach()  # [B, H, S]

        scores = -dist / self.temperature

        # causal mask
        mask = self.causal_mask[:S, :S].unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask, float("-inf"))

        if attention_mask is not None:
            # HF 风格 attention_mask: [B, 1, 1, S]，加性
            scores = scores + attention_mask

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        out = self.c_proj(out)
        return out, None  # 兼容 GPT2Attention 的 (attn_output, attn_weights) 返回格式
