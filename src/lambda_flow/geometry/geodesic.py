"""Λ-Flow 测地线运算。

对角近似下的测地线距离、指数映射、对数映射。

v3: 添加 chunked 距离矩阵计算（大序列下避免 O(S²D) 显存爆炸）。
    训练热路径上的算子（exp_map, log_map, parallel_transport）已为一阶近似，
    不在此文件内做额外优化。
"""

import torch
from typing import Optional

EPS = 1e-8


def geodesic_distance_diagonal(
    p: torch.Tensor,
    q: torch.Tensor,
    g_diag_p: Optional[torch.Tensor] = None,
    g_diag_q: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """对角近似下的测地线距离 d_g(p, q)。

    d_g² = Σ_μ (p_μ - q_μ)² / ḡ_μμ, 其中 ḡ = (g(p) + g(q)) / 2

    Args:
        p: [..., D]
        q: [..., D]
        g_diag_p: [..., D] p 处的度量
        g_diag_q: [..., D] q 处的度量

    Returns:
        distance: [...] 成对距离
    """
    delta = p - q
    if g_diag_p is None:
        return torch.sqrt((delta * delta).sum(dim=-1))

    if g_diag_q is None:
        g_avg = g_diag_p
    else:
        g_avg = (g_diag_p + g_diag_q) / 2.0

    return torch.sqrt((delta * delta / (g_avg + EPS)).sum(dim=-1))


def pairwise_geodesic_matrix(
    x: torch.Tensor,
    g_diag: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """计算序列中所有 token 对之间的测地线距离矩阵（分块版）。

    对于长序列 (S > chunk_size)，自动切分以避免 [B,S,S,D] 中间张量。

    Args:
        x: [B, S, D] 隐藏状态
        g_diag: [B, S, D] 对角度量
        chunk_size: 分块大小（沿第一维）

    Returns:
        D: [B, S, S] 距离矩阵，D[b, i, j] = d_g(x[b,i], x[b,j])
    """
    B, S, D = x.shape
    device = x.device

    if S <= chunk_size:
        # 小序列：直接批量计算
        xi = x.unsqueeze(2)       # [B, S, 1, D]
        xj = x.unsqueeze(1)       # [B, 1, S, D]
        delta = xi - xj           # [B, S, S, D]

        gi = g_diag.unsqueeze(2)  # [B, S, 1, D]
        gj = g_diag.unsqueeze(1)  # [B, 1, S, D]
        g_avg = (gi + gj) / 2.0

        d_sq = (delta * delta / (g_avg + EPS)).sum(dim=-1)
        return torch.sqrt(d_sq + EPS)

    # 大序列：分块计算，每次只算 [B, chunk, S]
    D_matrix = torch.zeros(B, S, S, device=device)
    for start in range(0, S, chunk_size):
        end = min(start + chunk_size, S)
        x_chunk = x[:, start:end, :]         # [B, chunk, D]
        g_chunk = g_diag[:, start:end, :]    # [B, chunk, D]

        xi = x_chunk.unsqueeze(2)       # [B, chunk, 1, D]
        xj = x.unsqueeze(1)             # [B, 1, S, D]
        delta = xi - xj                 # [B, chunk, S, D]

        gi = g_chunk.unsqueeze(2)       # [B, chunk, 1, D]
        gj = g_diag.unsqueeze(1)        # [B, 1, S, D]
        g_avg = (gi + gj) / 2.0

        d_sq = (delta * delta / (g_avg + EPS)).sum(dim=-1)
        D_matrix[:, start:end, :] = torch.sqrt(d_sq + EPS)

    return D_matrix


def exp_map_diagonal(
    p: torch.Tensor,
    v: torch.Tensor,
    g_diag: torch.Tensor,
) -> torch.Tensor:
    """对角近似下的指数映射 Exp_p(v)。

    法坐标系下：Exp_p(v)^μ ≈ p^μ + v^μ（一阶近似，忽略 Christoffel 二阶修正）。
    """
    return p + v


def log_map_diagonal(
    p: torch.Tensor,
    q: torch.Tensor,
    g_diag: torch.Tensor,
) -> torch.Tensor:
    """对角近似下的对数映射 Log_p(q)。

    一阶：Log_p(q)^μ ≈ (q - p)^μ。
    """
    return q - p


def parallel_transport_diagonal(
    v: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    g_diag_p: torch.Tensor,
    g_diag_q: torch.Tensor,
) -> torch.Tensor:
    """对角近似下的平行传输 PT_{p→q}(v)。

    简化版本：按度量缩放平移。
    PT(v)^μ = v^μ · sqrt(g_μμ(q) / g_μμ(p))
    """
    scale = torch.sqrt((g_diag_q + EPS) / (g_diag_p + EPS))
    return v * scale
