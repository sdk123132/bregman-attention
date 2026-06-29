"""Λ-Flow 非对角度量的曲率计算。

核心区别：
    - 对角度量 g = diag(1 + λσ²): 截面曲率 κ = 0（平直空间）
    - 非对角度量 g = I + λVV^T: 截面曲率 κ ≠ 0（真正弯曲的流形）

曲率张量层次：
    1. Riemann 曲率张量 R^l_{ijk}（最完整）
    2. Ricci 曲率张量 R_{ij} = R^k_{ikj}（缩并）
    3. 标量曲率 R = g^{ij} R_{ij}（完全缩并）
    4. 截面曲率 K(u,v)（几何直觉）

计算策略：
    1. 使用 autograd 计算 Christoffel 符号的导数（二阶度量导数）
    2. 向量化实现避免 Python 循环
    3. 用于诊断和可视化，不用于训练热路径
"""

import torch
from typing import Tuple, Optional


def riemann_curvature_tensor(
    Gamma: torch.Tensor,
    dGamma: torch.Tensor,
) -> torch.Tensor:
    """Riemann 曲率张量 R^l_{ijk}（向量化实现）。

    R^l_{ijk} = ∂_j Γ^l_{ik} - ∂_k Γ^l_{ij} + Γ^l_{jm} Γ^m_{ik} - Γ^l_{km} Γ^m_{ij}

    Args:
        Gamma: [B, S, D, D, D] Christoffel 符号 Γ^k_{ij}
            Gamma[..., k, i, j] = Γ^k_{ij}
        dGamma: [B, S, D, D, D, D] Christoffel 导数 ∂_l Γ^k_{ij}
            dGamma[..., l, k, i, j] = ∂_l Γ^k_{ij}

    Returns:
        R: [B, S, D, D, D, D] Riemann 张量
            R[..., l, i, j, k] = R^l_{ijk}
    """
    B, S, D = Gamma.shape[:3]
    device = Gamma.device

    # 1. 导数项：∂_j Γ^l_{ik} - ∂_k Γ^l_{ij}
    # dGamma[..., l, k, i, j] = ∂_l Γ^k_{ij}
    # 需要 ∂_j Γ^l_{ik} = dGamma[..., j, l, i, k]
    # 需要 ∂_k Γ^l_{ij} = dGamma[..., k, l, i, j]

    # 使用 einsum 重排索引
    # term1[..., l, i, j, k] = dGamma[..., j, l, i, k] = ∂_j Γ^l_{ik}
    term1 = dGamma.permute(0, 1, 4, 2, 5, 3)  # [B, S, j, l, i, k] → [B, S, l, i, j, k]
    # 不对，dGamma 的索引是 [l, k, i, j] = ∂_l Γ^k_{ij}
    # 需要 ∂_j Γ^l_{ik}，即 dGamma 中第一个索引=j, 第二个=l, 第三=i, 第四=k
    # dGamma[..., j, l, i, k]
    # 重排 [l, k, i, j] → [j, l, i, k] 即 permute(3, 0, 2, 1)
    # 但我们要输出 [l, i, j, k]，所以从 [j, l, i, k] 再 permute(1, 2, 0, 3)
    # 组合：permute(3, 0, 2, 1) → permute(1, 2, 0, 3) = permute(1, 2, 3, 0) 对后四维
    # 让我重新想：
    # dGamma 的维度：[B, S, α, β, γ, δ] 其中 dGamma[α, β, γ, δ] = ∂_α Γ^β_{γδ}
    # 需要 ∂_j Γ^l_{ik} = dGamma[j, l, i, k]
    # 输出 R[l, i, j, k]，所以需要从 dGamma[j, l, i, k] → R[l, i, j, k]
    # 即 permute: (2, 4, 3, 5) 对后四维 (α, β, γ, δ) → (γ, β, α, δ)
    # 不对，(j, l, i, k) 对应 (α, β, γ, δ) = (3, 0, 2, 1) 的逆
    # 让我用 einsum 更清楚

    # 使用 einsum: "bs jlik -> bs lijk"
    # dGamma: [B, S, α, β, γ, δ] = [B, S, j, l, i, k]
    # 重排为 [B, S, l, i, j, k]
    term1 = dGamma.permute(0, 1, 3, 4, 2, 5)  # [B, S, l, i, j, k]

    # 需要 ∂_k Γ^l_{ij} = dGamma[k, l, i, j]
    # 从 dGamma[α, β, γ, δ] = dGamma[k, l, i, j]
    # 重排为 [B, S, l, i, j, k]
    term2 = dGamma.permute(0, 1, 3, 4, 5, 2)  # [B, S, l, i, j, k]
    # 不对，dGamma[k, l, i, j] 对应 α=k, β=l, γ=i, δ=j
    # 要得到 [l, i, j, k] = [β, γ, δ, α]
    # permute(0, 1, 3, 4, 5, 2) 把 [α, β, γ, δ] → [β, γ, δ, α]
    # 即 (1, 2, 3, 0) 对后四维
    term2 = dGamma.permute(0, 1, 3, 4, 5, 2)
    # 让我验证：dGamma 的维度是 [B, S, α, β, γ, δ]
    # permute(0, 1, 3, 4, 5, 2) 把维度 0→0, 1→1, 3→2, 4→3, 5→4, 2→5
    # 即 [B, S, β, γ, δ, α] = [B, S, l, i, j, k] ✓
    # 但等等，term2 应该是 ∂_k Γ^l_{ij}，而 dGamma[α, β, γ, δ] = ∂_α Γ^β_{γδ}
    # 所以 ∂_k Γ^l_{ij} = dGamma[k, l, i, j]
    # 要得到 [l, i, j, k]，从 [k, l, i, j] 重排
    # 但 dGamma 的维度是 [B, S, α, β, γ, δ]，不是 [k, l, i, j]
    # 我需要从 dGamma 中提取 dGamma[k, l, i, j] 并放到 R[l, i, j, k]
    # 即 dGamma 的 α=k, β=l, γ=i, δ=j → R 的 l, i, j, k
    # 所以 R[..., l, i, j, k] = dGamma[..., k, l, i, j]
    # 即 R[..., β, γ, δ, α] = dGamma[..., α, β, γ, δ]
    # permute: (0, 1, 3, 4, 5, 2) 把 [B,S,α,β,γ,δ] → [B,S,β,γ,δ,α]
    # 这是对的！

    # 重新验证 term1：
    # R[..., l, i, j, k] += ∂_j Γ^l_{ik} = dGamma[j, l, i, k]
    # 即 dGamma 的 α=j, β=l, γ=i, δ=k → R 的 l, i, j, k
    # R[..., β, γ, α, δ] = dGamma[..., α, β, γ, δ]
    # permute: (0, 1, 3, 4, 2, 5) 把 [B,S,α,β,γ,δ] → [B,S,β,γ,α,δ]
    # 这是对的！

    diff_terms = term1 - term2

    # 2. 乘积项：Γ^l_{jm} Γ^m_{ik} - Γ^l_{km} Γ^m_{ij}
    # Gamma[..., k, i, j] = Γ^k_{ij}
    # term3[..., l, i, j, k] = Σ_m Γ^l_{jm} Γ^m_{ik}
    #   = Σ_m Gamma[..., l, j, m] * Gamma[..., m, i, k]
    term3 = torch.einsum("bsljm,bsmik->bslijk", Gamma, Gamma)

    # term4[..., l, i, j, k] = Σ_m Γ^l_{km} Γ^m_{ij}
    #   = Σ_m Gamma[..., l, k, m] * Gamma[..., m, i, j]
    term4 = torch.einsum("bslkm,bsmij->bslijk", Gamma, Gamma)

    R = diff_terms + term3 - term4

    return R


def ricci_curvature_tensor(
    R: torch.Tensor,
) -> torch.Tensor:
    """Ricci 曲率张量 R_{ij} = R^k_{ikj}（缩并 Riemann 张量）。

    Args:
        R: [B, S, D, D, D, D] Riemann 张量 R[..., l, i, j, k] = R^l_{ijk}

    Returns:
        Ric: [B, S, D, D] Ricci 张量 Ric[..., i, j] = R_{ij}
    """
    # R_{ij} = R^k_{ikj} = Σ_k R[..., k, i, k, j]
    # R: [B, S, l, i, j, k]
    # 需要 Σ_l R[..., l, i, l, j]
    Ric = torch.einsum("bslilj->bsij", R)
    return Ric


def scalar_curvature(
    Ric: torch.Tensor,
    g_inv: torch.Tensor,
) -> torch.Tensor:
    """标量曲率 R = g^{ij} R_{ij}。

    Args:
        Ric: [B, S, D, D] Ricci 张量
        g_inv: [B, S, D, D] 逆度量

    Returns:
        R: [B, S] 标量曲率
    """
    # R = Σ_{i,j} g^{ij} R_{ij}
    R = torch.einsum("bsij,bsij->bs", g_inv, Ric)
    return R


def sectional_curvature(
    R: torch.Tensor,
    g: torch.Tensor,
    u: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """截面曲率 K(u,v) = R(u,v,u,v) / (|u|²|v|² - <u,v>²)。

    如果没有指定 u, v，则计算所有坐标平面的截面曲率：
        K(e_i, e_j) = R_{ijij} / (g_{ii} g_{jj} - g_{ij}²)

    Args:
        R: [B, S, D, D, D, D] Riemann 张量 R[..., l, i, j, k]
        g: [B, S, D, D] 度量张量
        u: [B, S, D] 可选切向量
        v: [B, S, D] 可选切向量

    Returns:
        K: [B, S, D, D] 截面曲率 K[..., i, j] = K(e_i, e_j)
        或 [B, S] 如果指定了 u, v
    """
    B, S, D = g.shape[:3]
    device = g.device

    if u is not None and v is not None:
        # K(u,v) = R(u,v,u,v) / (|u|²|v|² - <u,v>²)
        # R(u,v,u,v) = g_{lm} R^l_{ijk} u^i v^j u^k v^m
        # 简化：R(u,v,u,v) = R_{ijkl} u^i v^j u^k v^l
        # 其中 R_{ijkl} = g_{lm} R^m_{ijk}

        # 降低指标：R_{ijkl} = g_{lm} R^m_{ijk}
        R_lower = torch.einsum("bslm,bsmijk->bsijkl", g, R)

        # R(u,v,u,v) = R_{ijkl} u^i v^j u^k v^l
        R_uvuv = torch.einsum("bsijkl,bi,bj,bk,bl->bs", R_lower, u, v, u, v)

        # |u|² = g_{ij} u^i u^j
        u_norm_sq = torch.einsum("bsij,bi,bj->bs", g, u, u)
        v_norm_sq = torch.einsum("bsij,bi,bj->bs", g, v, v)
        uv_inner = torch.einsum("bsij,bi,bj->bs", g, u, v)

        denom = u_norm_sq * v_norm_sq - uv_inner ** 2
        K = R_uvuv / (denom + 1e-8)
        return K

    else:
        # 所有坐标平面：K(e_i, e_j) = R_{ijij} / (g_{ii} g_{jj} - g_{ij}²)
        # 降低指标
        R_lower = torch.einsum("bslm,bsmijk->bsijkl", g, R)

        # 提取 R_{ijij}
        # R_lower[..., i, j, i, j] 但需要 i ≠ j
        # 使用对角线提取
        K_num = torch.zeros(B, S, D, D, device=device)
        for i in range(D):
            for j in range(D):
                if i != j:
                    K_num[..., i, j] = R_lower[..., i, j, i, j]

        # 分母：g_{ii} g_{jj} - g_{ij}²
        g_diag = torch.diagonal(g, dim1=-2, dim2=-1)  # [B, S, D]
        g_ii = g_diag.unsqueeze(-1)  # [B, S, D, 1]
        g_jj = g_diag.unsqueeze(-2)  # [B, S, 1, D]
        g_ij_sq = g ** 2

        K_denom = g_ii * g_jj - g_ij_sq
        K = K_num / (K_denom + 1e-8)

        # 对角线设为 0
        eye = torch.eye(D, device=device).view(1, 1, D, D)
        K = K * (1 - eye)

        return K


def curvature_report_full(
    g: torch.Tensor,
    g_inv: torch.Tensor,
    Gamma: torch.Tensor,
    dGamma: torch.Tensor,
) -> dict:
    """一站式曲率报告。

    Args:
        g: [B, S, D, D] 度量
        g_inv: [B, S, D, D] 逆度量
        Gamma: [B, S, D, D, D] Christoffel 符号
        dGamma: [B, S, D, D, D, D] Christoffel 导数

    Returns:
        dict with keys:
            'riemann': [B, S, D, D, D, D] Riemann 张量
            'ricci': [B, S, D, D] Ricci 张量
            'scalar': [B, S] 标量曲率
            'sectional': [B, S, D, D] 截面曲率
            'ricci_mean': [B] 平均 Ricci 对角元
            'scalar_mean': [B] 平均标量曲率
            'curvature_norm': [B] Riemann 张量范数
    """
    R = riemann_curvature_tensor(Gamma, dGamma)
    Ric = ricci_curvature_tensor(R)
    S = scalar_curvature(Ric, g_inv)
    K = sectional_curvature(R, g)

    return {
        "riemann": R,
        "ricci": Ric,
        "scalar": S,
        "sectional": K,
        "ricci_mean": Ric.diagonal(dim1=-2, dim2=-1).mean(dim=-1),
        "scalar_mean": S.mean(dim=-1),
        "curvature_norm": R.norm(dim=(-3, -2, -1)).mean(dim=-1),
    }


def compute_christoffel_derivative(
    h: torch.Tensor,
    metric_fn,
    create_graph: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算 Christoffel 符号及其导数。

    使用 autograd 计算：
        1. 度量 g(h)
        2. 度量雅可比 ∂g/∂h
        3. Christoffel 符号 Γ(h)
        4. Christoffel 导数 ∂Γ/∂h

    Args:
        h: [B, S, D] 隐状态
        metric_fn: 函数 h → (g, g_inv, sigma_sq, V)
        create_graph: 是否创建高阶计算图

    Returns:
        (Gamma, dGamma, g_inv) 元组
    """
    B, S, D = h.shape
    device = h.device

    # 启用梯度
    h = h.detach().requires_grad_(True)

    # 计算度量
    g, g_inv, sigma_sq, V = metric_fn(h)

    # 计算度量雅可比 ∂g_{μν}/∂h^ρ
    jac = torch.zeros(B, S, D, D, D, device=device)
    for mu in range(D):
        for nu in range(mu, D):  # 利用对称性
            g_mn = g[:, :, mu, nu]
            grad_outputs = torch.ones_like(g_mn)
            grad = torch.autograd.grad(
                g_mn, h,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
            )[0]
            jac[:, :, mu, nu, :] = grad
            if mu != nu:
                jac[:, :, nu, mu, :] = grad

    # 计算 Christoffel 符号
    from lambda_flow.geometry.christoffel_full import christoffel_full_vectorized
    Gamma = christoffel_full_vectorized(g_inv, jac)

    # 计算 Christoffel 导数 ∂Γ^k_{ij}/∂h^l
    dGamma = torch.zeros(B, S, D, D, D, D, device=device)
    for k in range(D):
        for i in range(D):
            for j in range(i, D):  # 利用 Γ^k_{ij} = Γ^k_{ji} 对称性
                Gamma_kij = Gamma[:, :, k, i, j]
                grad_outputs = torch.ones_like(Gamma_kij)
                grad = torch.autograd.grad(
                    Gamma_kij, h,
                    grad_outputs=grad_outputs,
                    create_graph=create_graph,
                    retain_graph=True,
                )[0]
                dGamma[:, :, :, k, i, j] = grad
                if i != j:
                    dGamma[:, :, :, k, j, i] = grad

    return Gamma, dGamma, g_inv
