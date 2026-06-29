"""Λ-Flow 完整度量加权注意力模块。

核心区别：
    - 对角度量：d² = Σ(q-k)²/g （平直空间，κ=0）
    - 完整度量：d² = (q-k)^T g^{-1} (q-k) （真正弯曲，κ≠0）

数学基础：
    对于低秩度量 g = I + λ diag(σ²) + λ V V^T：
    - 逆度量：g^{-1} = A^{-1} - A^{-1} V (I/λ + V^T A^{-1} V)^{-1} V^T A^{-1}
    - 度量加权距离：d²(q,k) = (q-k)^T g^{-1} (q-k)
    - 注意力权重：α = softmax(-d² / (2T))

与对角度量的本质区别：
    - 对角度量：只能缩放各维度，无法捕获维度间的相关性
    - 完整度量：可以捕获维度间的相关性（非对角项），产生真正的曲率效应

计算策略：
    1. 使用 Woodbury 公式高效计算 g^{-1}
    2. 对于每个 (q_i, k_j) 对，计算 d² = (q_i - k_j)^T g^{-1} (q_i - k_j)
    3. 使用分块计算避免 [B, S, S, D] 中间张量过大
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention


class FullMetricWeightedAttention(nn.Module):
    """完整度量加权注意力。

    度量加权距离（完整度量）:
        d²(i,j) = (q_i - k_j)^T g^{-1} (q_i - k_j)

    其中 g^{-1} 使用 Woodbury 公式高效计算。

    注意力权重:
        α_ij = softmax(-d²(i,j) / (2T)),  T = sqrt(d_head)

    Args:
        dim: 隐藏维度 D
        num_heads: 头数
        lambda_scale: λ 耦合系数
        rank: 低秩 r（用于度量预测器）
        max_seq_len: 最大序列长度（用于因果掩码）
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lambda_scale: float = 0.01,
        rank: int = 16,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lambda_scale = lambda_scale
        self.rank = rank
        self.temperature = math.sqrt(self.head_dim)

        # Q/K/V 投影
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
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: 输入 [B, S, D]
            sigma_sq_base: [B, S, D] 基础方差
            V: [B, S, D, r] 低秩因子
            mask: 可选掩码

        Returns:
            注意力输出 [B, S, D]
        """
        B, S, D = x.shape
        device = x.device

        # Q/K/V 投影
        qkv = self.c_attn(x)
        q, k, v = qkv.split(D, dim=2)

        # 变形为多头: [B, S, H, d] → [B, H, S, d]
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # 度量参数也变形为多头
        # sigma_sq_base: [B, S, D] → [B, H, S, d]
        sigma_sq_h = sigma_sq_base.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # V: [B, S, D, r] → [B, H, S, d, r]
        V_h = V.view(B, S, self.num_heads, self.head_dim, self.rank).transpose(1, 2)

        # 计算注意力分数（度量加权距离）
        scores = self._compute_weighted_scores(q, k, sigma_sq_h, V_h)

        # 因果掩码
        if mask is None:
            mask = self.causal_mask[:S, :S]
            mask = mask.unsqueeze(0).unsqueeze(0)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # 注意力权重
        attn = torch.softmax(scores, dim=-1)

        # 加权求和
        attn_out = torch.matmul(attn, v)

        # 变形回 [B, S, D]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        return self.c_proj(attn_out)

    def _compute_weighted_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:
        """计算度量加权距离注意力分数。

        d²(i,j) = (q_i - k_j)^T g^{-1} (q_i - k_j)

        使用 Woodbury 公式高效计算 g^{-1}。

        Args:
            q: [B, H, S, d] 查询
            k: [B, H, S, d] 键
            sigma_sq_base: [B, H, S, d] 基础方差
            V: [B, H, S, d, r] 低秩因子

        Returns:
            scores: [B, H, S, S] 注意力分数（-d² / (2T)）
        """
        B, H, S, d = q.shape
        r = V.shape[-1]
        device = q.device

        # 1. 计算 A^{-1} = 1 / (1 + λ σ²_base)
        A_inv_diag = 1.0 / (1.0 + self.lambda_scale * sigma_sq_base)  # [B, H, S, d]

        # 2. 计算中间矩阵 M = I/λ + V^T A^{-1} V
        #    V: [B, H, S, d, r]
        #    A^{-1}: [B, H, S, d] (对角)
        #    V^T A^{-1} V: [B, H, S, r, d] @ [B, H, S, d, d] @ [B, H, S, d, r]
        #                = [B, H, S, r, d] @ [B, H, S, d, r] = [B, H, S, r, r]

        # 由于 A^{-1} 是对角的，可以简化计算
        # V^T A^{-1} V = Σ_μ V_{μα} A^{-1}_μ V_{μβ}
        Vt_Ainv = V.transpose(-2, -1) * A_inv_diag.unsqueeze(-2)  # [B, H, S, r, d]
        Vt_Ainv_V = torch.matmul(Vt_Ainv, V)  # [B, H, S, r, r]

        M = torch.eye(r, device=device).view(1, 1, 1, r, r) / self.lambda_scale + Vt_Ainv_V

        # 3. M^{-1}
        M_inv = torch.linalg.inv(M)  # [B, H, S, r, r]

        # 4. 计算度量加权距离
        #    d²(i,j) = (q_i - k_j)^T g^{-1} (q_i - k_j)
        #    g^{-1} = A^{-1} - A^{-1} V M^{-1} V^T A^{-1}

        # 为了高效计算，我们将 g^{-1} 分解为两部分：
        #    d² = d²_A - d²_correction
        #    d²_A = (q-k)^T A^{-1} (q-k)  （对角部分）
        #    d²_correction = (q-k)^T A^{-1} V M^{-1} V^T A^{-1} (q-k)

        # 4.1 对角部分：d²_A = Σ_μ (q_μ - k_μ)² A^{-1}_μ
        # 对于每个 (i, j) 对，需要使用 A^{-1} 在某个点的值
        # 简化：使用 A^{-1} 在 i 点的值（或平均）
        # 更严格的实现需要数值积分

        # 当前简化：使用 A^{-1}[i] 作为近似
        # q: [B, H, S, d] → [B, H, S, 1, d]
        # k: [B, H, S, d] → [B, H, 1, S, d]
        # delta: [B, H, S, S, d]
        q_expanded = q.unsqueeze(3)  # [B, H, S, 1, d]
        k_expanded = k.unsqueeze(2)  # [B, H, 1, S, d]
        delta = q_expanded - k_expanded  # [B, H, S, S, d]

        # A_inv_diag: [B, H, S, d] → [B, H, S, 1, d]
        A_inv_expanded = A_inv_diag.unsqueeze(3)

        # d²_A = Σ_μ delta_μ² A^{-1}_μ
        d_sq_A = (delta * delta * A_inv_expanded).sum(dim=-1)  # [B, H, S, S]

        # 4.2 修正项：d²_correction = (q-k)^T A^{-1} V M^{-1} V^T A^{-1} (q-k)
        # A^{-1} V: [B, H, S, d] (对角) @ [B, H, S, d, r] = [B, H, S, d, r]
        Ainv_V = V * A_inv_diag.unsqueeze(-1)  # [B, H, S, d, r]

        # A^{-1} V M^{-1}: [B, H, S, d, r] @ [B, H, S, r, r] = [B, H, S, d, r]
        Ainv_V_Minv = torch.matmul(Ainv_V, M_inv)

        # V^T A^{-1}: [B, H, S, r, d]
        Vt_Ainv = Ainv_V.transpose(-2, -1)

        # 组合：A^{-1} V M^{-1} V^T A^{-1}
        # 这是一个 [B, H, S, d, d] 矩阵
        # 但直接计算会导致 [B, H, S, S, d, d] 中间张量
        # 使用分块计算

        # 简化：对于每个 (i, j)，计算
        # d²_correction = delta^T @ (Ainv_V_Minv[i] @ Vt_Ainv[i]) @ delta
        # 其中 Ainv_V_Minv[i] 是 i 点的值

        # Ainv_V_Minv: [B, H, S, d, r] → [B, H, S, 1, d, r]
        Ainv_V_Minv_expanded = Ainv_V_Minv.unsqueeze(3)

        # Vt_Ainv: [B, H, S, r, d] → [B, H, 1, S, r, d]
        Vt_Ainv_expanded = Vt_Ainv.unsqueeze(2)

        # 组合矩阵：[B, H, S, S, d, d]
        # correction_matrix = Ainv_V_Minv[i] @ Vt_Ainv[j]
        # 使用 einsum: "bhsdr, bhsrd -> bhsijdd" 太复杂
        # 简化：直接计算 delta^T @ correction_matrix @ delta

        # delta: [B, H, S, S, d]
        # Ainv_V_Minv: [B, H, S, d, r] → [B, H, S, 1, d, r]
        # Vt_Ainv: [B, H, S, r, d] → [B, H, 1, S, r, d]

        # 第一步：delta^T @ Ainv_V_Minv
        # delta: [B, H, S, S, d, 1]
        # Ainv_V_Minv: [B, H, S, 1, d, r]
        # 结果：[B, H, S, S, 1, r] = [B, H, S, S, r]
        delta_Ainv_V_Minv = torch.einsum(
            "bhsij d, bhsid r -> bhsij r",
            delta,
            Ainv_V_Minv_expanded.expand(-1, -1, -1, S, -1, -1),
        )

        # 第二步：结果 @ Vt_Ainv
        # [B, H, S, S, r] @ [B, H, S, S, r, d] → [B, H, S, S, d]
        # Vt_Ainv: [B, H, S, r, d] → [B, H, 1, S, r, d] → [B, H, S, S, r, d]
        Vt_Ainv_expanded2 = Vt_Ainv.unsqueeze(2).expand(-1, -1, -1, S, -1, -1)

        # [B, H, S, S, r] @ [B, H, S, S, r, d] → [B, H, S, S, d]
        delta_correction = torch.einsum(
            "bhsij r, bhsij rd -> bhsij d",
            delta_Ainv_V_Minv,
            Vt_Ainv_expanded2,
        )

        # 第三步：delta^T @ delta_correction
        # [B, H, S, S, d] @ [B, H, S, S, d] → [B, H, S, S]
        d_sq_correction = (delta * delta_correction).sum(dim=-1)

        # 4.3 最终度量加权距离
        d_sq = d_sq_A - d_sq_correction

        # 数值稳定性：clamp 防止负值
        d_sq = torch.clamp(d_sq, min=0.0)

        # 5. 注意力分数：-d² / (2T)
        scores = -d_sq / (2.0 * self.temperature)

        return scores


def copy_gpt2_attention_weights(
    lambda_attn: FullMetricWeightedAttention, gpt2_attn: GPT2Attention
) -> None:
    """将 GPT2Attention 的 Conv1D 权重直接复制到 FullMetricWeightedAttention。"""
    with torch.no_grad():
        lambda_attn.c_attn.weight.copy_(gpt2_attn.c_attn.weight)
        if hasattr(gpt2_attn.c_attn, "bias") and gpt2_attn.c_attn.bias is not None:
            lambda_attn.c_attn.bias.copy_(gpt2_attn.c_attn.bias)

        lambda_attn.c_proj.weight.copy_(gpt2_attn.c_proj.weight)
        if hasattr(gpt2_attn.c_proj, "bias") and gpt2_attn.c_proj.bias is not None:
            lambda_attn.c_proj.bias.copy_(gpt2_attn.c_proj.bias)
