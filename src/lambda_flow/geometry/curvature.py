"""Λ-Flow 曲率计算。

截面曲率、Ricci 曲率、标量曲率。
全部基于对角度量 g_{μν} = δ_{μν}(1 + λσ²_μ) 的显式公式。

v3: 全部 Python 循环替换为向量化 einsum / batch 运算。
"""

import torch
from typing import Tuple, Optional


# ---- 私有工具 ----

def _finite_diff_gradient(x: torch.Tensor) -> torch.Tensor:
    """用有限差分近似 ∂x^μ / ∂h^ν。

    返回 [B, S, D, D] — 对于每个输出维度 μ，其关于输入维度 ν 的梯度。

    注意：仅用于 curvature/christoffel 诊断，训练时不应调用。
    """
    B, S, D = x.shape
    device = x.device
    grad = torch.zeros(B, S, D, D, device=device)

    if S >= 3:
        # 中心差分沿序列方向 — 避免 [B,S,D,D] 显式广播
        diff = (x[:, 2:, :] - x[:, :-2, :]) / 2.0         # [B, S-2, D]
        grad[:, 1:-1] = diff.unsqueeze(-1).expand(-1, -1, -1, D)
        # 边界：单侧差分
        grad[:, 0] = (x[:, 1] - x[:, 0]).unsqueeze(-1).expand(-1, -1, D)
        grad[:, -1] = (x[:, -1] - x[:, -2]).unsqueeze(-1).expand(-1, -1, D)
    else:
        grad[:, 0] = 0.0

    # 沿特征维度的对角结构
    idx = torch.arange(D, device=device)
    grad[:, :, idx, idx] += x[:, :, idx]

    return grad


# ---- 公开 API ----

def sectional_curvature_diagonal(
    g_diag: torch.Tensor,
    sigma_sq: torch.Tensor,
    lambda_scale: float,
) -> torch.Tensor:
    """对角度量下的截面曲率（向量化实现）。

    Sec(μ,ν) = -λ²/(4·g_μμ·g_νν) · (∂_νσ²_μ · ∂_μσ²_ν − ∂_μσ²_μ · ∂_νσ²_ν)

    Args:
        g_diag: [B, S, D]
        sigma_sq: [B, S, D]
        lambda_scale: λ

    Returns:
        sec: [B, S, D, D] — Sec[μ, ν] = Sec(e_μ, e_ν)
    """
    B, S, D = g_diag.shape
    device = g_diag.device
    D_eff = min(D, 64)

    grad = _finite_diff_gradient(sigma_sq)              # [B, S, D, D]
    g_inv = 1.0 / (g_diag + 1e-8)                       # [B, S, D]

    # ---- 向量化：一次计算所有 (μ,ν) 对 ----
    g_eff = grad[:, :, :D_eff, :D_eff]                  # [B, S, D_eff, D_eff]
    g_inv_eff = g_inv[:, :, :D_eff]                     # [B, S, D_eff]

    # cross = ∂_ν σ²_μ · ∂_μ σ²_ν = g_eff * g_eff^T
    cross = g_eff * g_eff.transpose(-2, -1)             # [B, S, D_eff, D_eff]

    # diag = ∂_μ σ²_μ · ∂_ν σ²_ν (outer product of diagonal)
    diag_entries = g_eff.diagonal(dim1=-2, dim2=-1)     # [B, S, D_eff]
    diag = diag_entries.unsqueeze(-1) * diag_entries.unsqueeze(-2)  # [B, S, D_eff, D_eff]

    # 缩放因子: −λ² / (4·g_μμ·g_νν)
    prefactor = -0.25 * lambda_scale * lambda_scale
    inv_outer = g_inv_eff.unsqueeze(-1) * g_inv_eff.unsqueeze(-2)  # [B,S,D_eff,D_eff]

    sec = prefactor * inv_outer * (cross - diag)

    # 对角线应为 0（公式保证）
    eye_mask = 1.0 - torch.eye(D_eff, device=device).unsqueeze(0).unsqueeze(0)
    sec = sec * eye_mask

    return sec


def ricci_curvature_diagonal(
    g_diag: torch.Tensor,
    sectional: Optional[torch.Tensor] = None,
    lambda_scale: float = 0.01,
) -> torch.Tensor:
    """Ricci 曲率张量 R_{μν}（向量化实现）。

    R_{μμ} = Σ_{ν≠μ} Sec(e_μ, e_ν)
    """
    if sectional is None:
        sigma_sq = (g_diag - 1.0) / (lambda_scale + 1e-8)
        sectional = sectional_curvature_diagonal(g_diag, sigma_sq, lambda_scale)

    # 向量化：直接取对角线
    ricci_diag_values = sectional.sum(dim=-1)           # [B, S, D_eff]
    ricci = torch.diag_embed(ricci_diag_values)          # [B, S, D_eff, D_eff]
    return ricci


def scalar_curvature_diagonal(
    g_diag: torch.Tensor,
    ricci: Optional[torch.Tensor] = None,
    lambda_scale: float = 0.01,
) -> torch.Tensor:
    """标量曲率 R = g^{μν} R_{μν} = Σ_μ R_{μμ} / g_{μμ}（向量化实现）。
    """
    if ricci is None:
        ricci = ricci_curvature_diagonal(g_diag, lambda_scale=lambda_scale)

    D_eff = ricci.shape[-1]
    g_inv = 1.0 / (g_diag[:, :, :D_eff] + 1e-8)         # [B, S, D_eff]
    ricci_diag = ricci.diagonal(dim1=-2, dim2=-1)       # [B, S, D_eff]

    R = (g_inv * ricci_diag).sum(dim=-1)                 # [B, S]
    return R


def curvature_report(
    g_diag: torch.Tensor,
    lambda_scale: float = 0.01,
    compute_sectional: bool = False,
) -> dict:
    """一站式曲率报告（向量化实现）。

    Returns:
        dict with keys:
        - 'scalar': [B, S] 标量曲率
        - 'ricci_diag': [B, S, D] Ricci 对角度量
        - 'ricci_mean': [B] 平均 Ricci
        - 'ricci_max': [B] 最大 Ricci
        - 'sectional' (if compute_sectional): [B, S, D, D]
        - 'compress_ratio': float — R≈0 的 token 比例
    """
    B, S, D = g_diag.shape

    sigma_sq = (g_diag - 1.0) / (lambda_scale + 1e-8)
    sec = sectional_curvature_diagonal(g_diag, sigma_sq, lambda_scale)
    ricci = ricci_curvature_diagonal(g_diag, sec)
    R = scalar_curvature_diagonal(g_diag, ricci)

    # 向量化取 Ricci 对角线
    ricci_diag = ricci.diagonal(dim1=-2, dim2=-1)       # [B, S, D_eff]

    # 压缩比
    compress_mask = (R.abs() < 1e-4).float()
    compress_ratio = compress_mask.mean().item()

    report = {
        "scalar": R,
        "ricci_diag": ricci_diag,
        "ricci_mean": ricci_diag.mean(dim=(1, 2)),
        "ricci_max": ricci_diag.max(dim=-1).values.max(dim=-1).values,
        "compress_ratio": compress_ratio,
    }

    if compute_sectional:
        report["sectional"] = sec

    return report
