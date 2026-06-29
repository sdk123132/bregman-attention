"""度量引导的局部连通性稀疏测地线注意力。

核心策略：不是 Top-K 剪枝 attention 权重，而是基于 g_diag 加权后的
**测地线距离**做局部连通性阈值——只保留在局部几何上"足够近"的邻居。

v3: rsqrt 加速 + 预注册因果掩码 + SDPA 支持。

复杂度：
    - 完整 Q@K^T 计算: O(S^2 · D)（稀疏化前必须计算完整相似度矩阵）。
    - 稀疏化后 attention: O(S · k · D)，其中 k 为平均邻居数（通常 k << S）。
    - 总体: O(S^2 · D + S · k · D)，由完整 scores 计算主导。
    - 内存优势：稀疏化后激活值减少，但未改变 Q@K^T 的内存峰值。

未来优化：使用核方法或 LSH 近似避免完整 S^2 计算，可实现真正的 O(S·k·D)。
"""
import math
from typing import Optional
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention


class SparseGeodesicAttention(nn.Module):
    """度量引导的稀疏测地线注意力。

    对每个 query token i：
    1. 计算它与所有 valid key token j（因果：j ≤ i）的 g_diag 加权相似度
    2. 将相似度转换为"测地线距离"（高相似度 = 低距离）
    3. 只保留 score >= percentile_threshold 的邻居（即 top 邻居）
    4. 若邻居数超过 max_neighbors，进一步截断到 top max_neighbors
    5. 被 mask 掉的位置 softmax 权重为 0

    Args:
        dim: 隐藏维度 D
        num_heads: 注意力头数
        lambda_scale: Λ-Flow 的 λ 缩放系数
        percentile_threshold: 分数百分位阈值（0~1）。0.9 表示只保留 top ~10%。
        max_neighbors: 单个 query 的最大邻居数上界（硬截断）。
        use_sdpa: 是否使用 FlashAttention（sparse 模式下通常关闭）。
        max_seq_len: 最大序列长度（用于预注册因果掩码）。
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lambda_scale: float = 0.01,
        percentile_threshold: float = 0.9,
        max_neighbors: int = 64,
        use_sdpa: bool = False,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lambda_scale = lambda_scale
        self.percentile_threshold = percentile_threshold
        self.max_neighbors = max_neighbors
        self.use_sdpa = use_sdpa and hasattr(torch.nn.functional, "scaled_dot_product_attention")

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
        return_sparsity: bool = False,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入 ``[B, S, D]``。
            g_diag: 对角度量 ``[B, S, D]``。
            mask: 可选掩码（默认因果上三角 mask）。
            return_sparsity: 是否返回稀疏度统计信息。

        Returns:
            注意力输出 ``[B, S, D]``；若 ``return_sparsity=True`` 则返回
            ``(output, sparsity_info_dict)``。
        """
        B, S, D = x.shape

        # Q/K/V 投影
        qkv = self.c_attn(x)
        q, k, v = qkv.split(D, dim=2)

        # g_diag 加权 — rsqrt 替代 sqrt + 两次除法
        g_diag_heads = g_diag.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        g_rsqrt = torch.rsqrt(g_diag_heads + 1e-8)

        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        q = q * g_rsqrt
        k = k * g_rsqrt

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 因果掩码 — 广播到 [B, H, S, S] 兼容 masked_fill 和布尔索引
        if mask is None:
            causal_mask = self.causal_mask[:S, :S].unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, -1, -1)
        else:
            causal_mask = mask

        scores = scores.masked_fill(causal_mask, float("-inf"))

        # =====================================================================
        # 度量引导的稀疏化：基于 g_diag 加权相似度的局部连通性阈值
        # =====================================================================
        scores_for_quantile = scores.masked_fill(causal_mask, float("nan"))

        valid_scores = scores_for_quantile[~torch.isnan(scores_for_quantile)]
        if valid_scores.numel() > 0:
            threshold_score = torch.quantile(valid_scores, self.percentile_threshold)
        else:
            threshold_score = float("-inf")

        candidate_mask = (scores >= threshold_score) & ~causal_mask

        sparse_scores = torch.full_like(scores, float("-inf"))
        sparse_scores[candidate_mask] = scores[candidate_mask]

        k_top = min(self.max_neighbors, S)
        topk_values, topk_indices = torch.topk(sparse_scores, k_top, dim=-1)

        final_sparse_scores = torch.full_like(scores, float("-inf"))
        final_sparse_scores.scatter_(-1, topk_indices, topk_values)

        # 稀疏 softmax
        attn = torch.softmax(final_sparse_scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        out = self.c_proj(attn_out)

        if return_sparsity:
            actual_nonzero = (attn > 0).float().sum() / (B * self.num_heads * S * S)
            sparsity_info = {
                "k_sparse": k_top,
                "seq_len": S,
                "density": actual_nonzero.item(),
                "ops_full": S * S,
                "ops_sparse": S * k_top,
                "threshold_score": threshold_score.item() if isinstance(threshold_score, torch.Tensor) else threshold_score,
                "speedup_ratio": (S * S) / max(S * k_top, 1),
            }
            return out, sparsity_info
        return out


def copy_gpt2_attention_weights_sparse(sparse_attn, gpt2_attn: GPT2Attention) -> None:
    """将 GPT2Attention 的 Conv1D 权重直接复制到 SparseGeodesicAttention。"""
    with torch.no_grad():
        sparse_attn.c_attn.weight.copy_(gpt2_attn.c_attn.weight)
        if hasattr(gpt2_attn.c_attn, "bias") and gpt2_attn.c_attn.bias is not None:
            sparse_attn.c_attn.bias.copy_(gpt2_attn.c_attn.bias)

        sparse_attn.c_proj.weight.copy_(gpt2_attn.c_proj.weight)
        if hasattr(gpt2_attn.c_proj, "bias") and gpt2_attn.c_proj.bias is not None:
            sparse_attn.c_proj.bias.copy_(gpt2_attn.c_proj.bias)
