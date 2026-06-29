"""Λ-Flow Christoffel 符号计算。

对角度量下 Christoffel 符号的显式公式。

v3: 消除内层 Python for 循环（μ 保留外层，ν 完全向量化）。
"""

import torch
from typing import Optional


def christoffel_diagonal(
    g_diag: torch.Tensor,
    sigma_sq: torch.Tensor,
    grad_sigma: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """计算对角度量 g_{μν} = δ_{μν}(1 + λσ²_μ) 的 Christoffel 符号。

    Christoffel 公式：
    Γ^μ_{νρ} = (1/2) g^{μα} (∂_ν g_{αρ} + ∂_ρ g_{αν} - ∂_α g_{νρ})

    对角度量下简化（T1 已证）：
    Γ^μ_{νρ} = λ/(2(1+λσ²_μ)) · (∂_ν σ²_μ · δ_{μρ} + ∂_ρ σ²_μ · δ_{μν} - ∂_μ σ²_ν · δ_{νρ})

    Args:
        g_diag: [B, S, D] 对角度量
        sigma_sq: [B, S, D] σ² 向量
        grad_sigma: [B, S, D, D] ∇σ² 的 Jacobian（可选，自动用有限差分）

    Returns:
        Gamma: [B, S, D, D, D] Christoffel 符号 Γ^μ_{νρ}
    """
    B, S, D = g_diag.shape
    device = g_diag.device
    D_eff = min(D, 64)

    if grad_sigma is None:
        grad_sigma = _finite_diff_gradient(sigma_sq)

    g_inv = 1.0 / (g_diag + 1e-8)  # [B, S, D]

    Gamma = torch.zeros(B, S, D, D, D, device=device)
    idx = torch.arange(D_eff, device=device)

    # 外层循环（μ：前 D_eff 维），内层全部向量化
    for mu in range(D_eff):
        inv_mu = g_inv[:, :, mu]                            # [B, S]

        # Term 1 & 2: 0.5 * g_inv[μ] * grad[:,:, ν, μ] 共享
        grad_contrib = 0.5 * inv_mu.unsqueeze(-1) * grad_sigma[:, :, :D_eff, mu]  # [B,S,D_eff]

        # Term 1: Γ^μ_{ν, ρ=μ} (仅在 ρ=μ 时非零)
        Gamma[:, :, mu, :D_eff, mu] += grad_contrib

        # Term 2: Γ^μ_{ν=μ, ρ} (仅在 ν=μ 时非零)
        Gamma[:, :, mu, mu, :D_eff] += grad_contrib

        # Term 3: Γ^μ_{ν=ρ} = −0.5 * g_inv[μ] * grad[:,:, μ, ν]
        # 向量化对标量索引 ν=ρ
        Gamma[:, :, mu, idx, idx] -= 0.5 * inv_mu.unsqueeze(-1) * grad_sigma[:, :, mu, idx]

    return Gamma


def christoffel_bound(lambda_scale: float, dim: int, L: float, eps: float) -> float:
    """返回 Christoffel 符号的 C^∞ 上界（T1 结果）。

    C_Γ = 3λL / (2(1 + λε))

    Args:
        lambda_scale: λ 参数
        dim: 流形维度 D
        L: ‖∇σ²‖_∞（Lipschitz 常数）
        eps: σ² 的下界
    """
    return 3.0 * lambda_scale * L / (2.0 * (1.0 + lambda_scale * eps))


def _finite_diff_gradient(x: torch.Tensor) -> torch.Tensor:
    """用有限差分近似 ∂x / ∂q（沿序列位置 q 的梯度）。

    注意：Christoffel 符号严格定义需要 ∂g/∂h^ν（对隐状态空间坐标的梯度），
    而非 ∂g/∂q（对序列位置的梯度）。当前实现为沿序列位置的差分近似，
    仅用于 diagnostic 模式下的快速曲率估计，不具备严格的几何协变性。

    正确实现应使用 torch.autograd.grad 对 h 求梯度（见 _autograd_gradient_wrt_hidden）。

    返回 [B, S, D, D] — 沿序列位置 q 的有限差分，并附加特征维度对角结构。
    """
    B, S, D = x.shape
    device = x.device

    grad = torch.zeros(B, S, D, D, device=device)

    if S >= 3:
        diff = (x[:, 2:, :] - x[:, :-2, :]) / 2.0        # [B, S-2, D]
        grad[:, 1:-1] = diff.unsqueeze(-1).expand(-1, -1, -1, D)
        grad[:, 0] = (x[:, 1] - x[:, 0]).unsqueeze(-1).expand(-1, -1, D)
        grad[:, -1] = (x[:, -1] - x[:, -2]).unsqueeze(-1).expand(-1, -1, D)
    else:
        grad[:, 0] = 0.0

    # 沿特征维度的对角结构
    idx = torch.arange(D, device=device)
    grad[:, :, idx, idx] += x[:, :, idx]

    return grad
