"""Λ-Flow 非对角度量的 Christoffel 符号计算。

核心区别：
    - 对角度量 g = diag(1 + λσ²): 截面曲率 κ = 0（平直空间）
    - 非对角度量 g = I + λVV^T: 截面曲率 κ ≠ 0（真正弯曲的流形）

Christoffel 符号公式：
    Γ^k_ij = (1/2) g^{kl} (∂_i g_{jl} + ∂_j g_{il} - ∂_l g_{ij})

其中 ∂_i g_{jl} = ∂g_{jl}/∂h^i 是度量对隐状态的雅可比。

对于低秩度量 g = I + λ diag(σ²) + λ V V^T：
    ∂g_{μν}/∂h^ρ = λ ∂σ²_μ/∂h^ρ δ_{μν}
                   + λ Σ_α (∂V_{μα}/∂h^ρ V_{να} + V_{μα} ∂V_{να}/∂h^ρ)

计算策略：
    1. 使用 torch.autograd 计算雅可比（精确，但计算代价高）
    2. 用于诊断和可视化，不用于训练热路径
    3. 训练时使用一阶近似（局部常数度量）
"""

import torch
from typing import Tuple, Optional


def compute_metric_jacobian_autograd(
    h: torch.Tensor,
    metric_fn,
    create_graph: bool = False,
) -> torch.Tensor:
    """使用 autograd 计算度量对隐状态的雅可比 ∂g_{μν}/∂h^ρ。

    Args:
        h: [B, S, D] 隐状态
        metric_fn: 函数 h → g [B, S, D, D]
        create_graph: 是否创建计算图（用于高阶导数）

    Returns:
        jac: [B, S, D, D, D] 雅可比张量
            jac[b, s, μ, ν, ρ] = ∂g_{μν}(h[b,s]) / ∂h^ρ[b,s]
    """
    B, S, D = h.shape
    device = h.device

    # 启用梯度
    h.requires_grad_(True)

    # 计算度量
    g = metric_fn(h)  # [B, S, D, D]

    # 初始化雅可比
    jac = torch.zeros(B, S, D, D, D, device=device)

    # 逐元素计算雅可比
    # 对于每个 (μ, ν)，计算 ∂g_{μν}/∂h
    for mu in range(D):
        for nu in range(D):
            # 提取 g_{μν}
            g_mn = g[:, :, mu, nu]  # [B, S]

            # 计算梯度 ∂g_{μν}/∂h
            grad = torch.autograd.grad(
                g_mn.sum(),
                h,
                create_graph=create_graph,
                retain_graph=True,
            )[0]  # [B, S, D]

            jac[:, :, mu, nu, :] = grad

    return jac


def compute_metric_jacobian_low_rank(
    h: torch.Tensor,
    sigma_sq_base: torch.Tensor,
    V: torch.Tensor,
    lambda_scale: float,
    predictor,
) -> torch.Tensor:
    """低秩度量的雅可比完整计算。

    对于 g = I + λ diag(σ²) + λ V V^T：
        ∂g_{μν}/∂h^ρ = λ ∂σ²_μ/∂h^ρ δ_{μν}
                       + λ Σ_α (∂V_{μα}/∂h^ρ V_{να} + V_{μα} ∂V_{να}/∂h^ρ)

    本实现补全了先前版本缺失的 V 雅可比项，这是产生非零非对角曲率的
    必要条件。若仅保留 σ² 项，则度量退化为对角，Riemann 张量为零。

    Args:
        h: [B, S, D] 隐状态（必须 requires_grad）
        sigma_sq_base: [B, S, D] 基础方差（从 predictor(h) 获得）
        V: [B, S, D, r] 低秩因子（从 predictor(h) 获得）
        lambda_scale: λ
        predictor: FullMetricPredictor 实例（仅用于类型引用，不再调用）

    Returns:
        jac: [B, S, D, D, D] 雅可比张量
            jac[b, s, μ, ν, ρ] = ∂g_{μν}(h[b,s]) / ∂h^ρ[b,s]
    """
    B, S, D = h.shape
    r = V.shape[-1]
    device = h.device

    # 确保 h 在计算图中
    if not h.requires_grad:
        h = h.detach().requires_grad_(True)
        # 重新前向得到计算图中的 sigma_sq_base, V
        with torch.enable_grad():
            g_full, _, log_var_base, V = predictor(h)
            sigma_sq_base = torch.exp(log_var_base)

    # 1. 计算 σ² 对 h 的雅可比: jac_sigma[μ, ρ] = ∂σ²_μ/∂h^ρ
    jac_sigma = torch.zeros(B, S, D, D, device=device)
    for mu in range(D):
        sigma_mu = sigma_sq_base[:, :, mu]  # [B, S]
        grad = torch.autograd.grad(
            sigma_mu.sum(),
            h,
            retain_graph=True,
            create_graph=False,
        )[0]  # [B, S, D]
        jac_sigma[:, :, mu, :] = grad

    # 2. 计算 V 对 h 的雅可比: jac_V[μ, α, ρ] = ∂V_{μα}/∂h^ρ
    #    V: [B, S, D, r]，对每个 α 计算一列 V[:, :, :, α] 对 h 的梯度
    jac_V = torch.zeros(B, S, D, r, D, device=device)
    for alpha in range(r):
        V_alpha = V[:, :, :, alpha]  # [B, S, D]
        # 对 V_alpha 的每个 μ 求梯度会重复 D 次前向，改为一次性对 V_alpha.sum(dim=-1)
        # 不行，那样所有 μ 共享一个梯度。必须逐 μ。
        for mu in range(D):
            grad = torch.autograd.grad(
                V_alpha[:, :, mu].sum(),
                h,
                retain_graph=True,
                create_graph=False,
            )[0]  # [B, S, D]
            jac_V[:, :, mu, alpha, :] = grad

    # 3. 组合雅可比
    #    jac[μ, ν, ρ] = λ ∂σ²_μ/∂h^ρ δ_{μν}
    #                 + λ Σ_α (∂V_{μα}/∂h^ρ V_{να} + V_{μα} ∂V_{να}/∂h^ρ)
    jac = torch.zeros(B, S, D, D, D, device=device)

    # 对角项: λ ∂σ²_μ/∂h^ρ δ_{μν}
    for mu in range(D):
        jac[:, :, mu, mu, :] = lambda_scale * jac_sigma[:, :, mu, :]

    # 低秩项: λ Σ_α (∂V_{μα}/∂h^ρ V_{να} + V_{μα} ∂V_{να}/∂h^ρ)
    # 利用对称性 jac[μ, ν, ρ] = jac[ν, μ, ρ]，只算 term_a 再加其转置
    #   term_a[μ, ν, ρ] = Σ_α jac_V[μ, α, ρ] * V[ν, α]
    #   term_b[μ, ν, ρ] = term_a[ν, μ, ρ]  (由对称性)
    # jac_V: [B, S, μ, α, ρ], V: [B, S, ν, α]
    # 输出:   [B, S, μ, ν, ρ]
    term_a = torch.einsum("bsmar,bsnar->bsmnr", jac_V, V)
    term_b = term_a.transpose(-2, -3)  # 交换 μ, ν
    jac = jac + lambda_scale * (term_a + term_b)

    return jac


def christoffel_full(
    g: torch.Tensor,
    g_inv: torch.Tensor,
    jac: torch.Tensor,
) -> torch.Tensor:
    """计算非对角度量的 Christoffel 符号。

    Γ^k_ij = (1/2) g^{kl} (∂_i g_{jl} + ∂_j g_{il} - ∂_l g_{ij})

    Args:
        g: [B, S, D, D] 度量张量
        g_inv: [B, S, D, D] 逆度量
        jac: [B, S, D, D, D] 雅可比 ∂g_{μν}/∂h^ρ

    Returns:
        Gamma: [B, S, D, D, D] Christoffel 符号 Γ^k_ij
            Gamma[b, s, k, i, j] = Γ^k_ij(h[b,s])
    """
    B, S, D = g.shape[:3]
    device = g.device

    # jac[μ, ν, ρ] = ∂g_{μν}/∂h^ρ
    # 需要重排为 jac[i, j, l] = ∂_i g_{jl}

    # 初始化 Christoffel 符号
    Gamma = torch.zeros(B, S, D, D, D, device=device)

    # 对每个 k, i, j 计算 Γ^k_ij
    for k in range(D):
        for i in range(D):
            for j in range(D):
                # Γ^k_ij = (1/2) Σ_l g^{kl} (∂_i g_{jl} + ∂_j g_{il} - ∂_l g_{ij})
                term = torch.zeros(B, S, device=device)

                for l in range(D):
                    # ∂_i g_{jl} = jac[j, l, i]
                    dg_jl_i = jac[:, :, j, l, i]
                    # ∂_j g_{il} = jac[i, l, j]
                    dg_il_j = jac[:, :, i, l, j]
                    # ∂_l g_{ij} = jac[i, j, l]
                    dg_ij_l = jac[:, :, i, j, l]

                    term += g_inv[:, :, k, l] * (dg_jl_i + dg_il_j - dg_ij_l)

                Gamma[:, :, k, i, j] = 0.5 * term

    return Gamma


def christoffel_full_vectorized(
    g_inv: torch.Tensor,
    jac: torch.Tensor,
) -> torch.Tensor:
    """Christoffel 符号的向量化实现（避免 Python 循环）。

    Γ^k_ij = (1/2) g^{kl} (∂_i g_{jl} + ∂_j g_{il} - ∂_l g_{ij})

    Args:
        g_inv: [B, S, D, D] 逆度量
        jac: [B, S, D, D, D] 雅可比 jac[μ, ν, ρ] = ∂g_{μν}/∂h^ρ

    Returns:
        Gamma: [B, S, D, D, D] Christoffel 符号
    """
    B, S, D = g_inv.shape[:3]
    device = g_inv.device

    # jac[μ, ν, ρ] = ∂g_{μν}/∂h^ρ
    # 需要计算：
    #   term1[k, i, j] = Σ_l g^{kl} ∂_i g_{jl} = Σ_l g^{kl} jac[j, l, i]
    #   term2[k, i, j] = Σ_l g^{kl} ∂_j g_{il} = Σ_l g^{kl} jac[i, l, j]
    #   term3[k, i, j] = Σ_l g^{kl} ∂_l g_{ij} = Σ_l g^{kl} jac[i, j, l]

    # term1: g^{kl} jac[j, l, i]
    # g_inv: [B, S, D, D] (k, l)
    # jac: [B, S, D, D, D] (j, l, i)
    # 使用 einsum: "b skl, b jli -> b kji" 但需要重排
    # 重排 jac: [B, S, D, D, D] (j, l, i) → [B, S, D, D, D] (l, j, i)
    jac_perm1 = jac.permute(0, 1, 3, 2, 4)  # [B, S, l, j, i]
    # g_inv: [B, S, k, l] @ jac_perm1: [B, S, l, j, i] → [B, S, k, j, i]
    term1 = torch.einsum("bskl,bslji->bskji", g_inv, jac_perm1)

    # term2: g^{kl} jac[i, l, j]
    # 重排 jac: [B, S, D, D, D] (i, l, j) → [B, S, D, D, D] (l, i, j)
    jac_perm2 = jac.permute(0, 1, 3, 2, 4)  # [B, S, l, i, j] (交换 i, l)
    # 实际上 jac[i, l, j] 需要重排为 [B, S, l, i, j]
    jac_perm2 = jac.permute(0, 1, 3, 2, 4)  # [B, S, l, i, j]
    # 不对，jac 的索引是 [μ, ν, ρ]，所以 jac[i, l, j] 对应 jac[:, :, i, l, j]
    # 需要重排为 [B, S, l, i, j]
    jac_perm2 = jac.permute(0, 1, 3, 2, 4)  # [B, S, l, ν, ρ] = [B, S, l, i, j]
    # g_inv: [B, S, k, l] @ jac_perm2: [B, S, l, i, j] → [B, S, k, i, j]
    term2 = torch.einsum("bskl,bslij->bskij", g_inv, jac_perm2)

    # term3: g^{kl} jac[i, j, l]
    # jac[i, j, l] 对应 jac[:, :, i, j, l]
    # 需要重排为 [B, S, l, i, j]
    jac_perm3 = jac.permute(0, 1, 4, 2, 3)  # [B, S, ρ, μ, ν] = [B, S, l, i, j]
    # g_inv: [B, S, k, l] @ jac_perm3: [B, S, l, i, j] → [B, S, k, i, j]
    term3 = torch.einsum("bskl,bslij->bskij", g_inv, jac_perm3)

    # Γ^k_ij = (1/2) (term1 + term2 - term3)
    # term1 是 [B, S, k, j, i]，需要重排为 [B, S, k, i, j]
    term1_perm = term1.permute(0, 1, 2, 4, 3)  # [B, S, k, i, j]

    Gamma = 0.5 * (term1_perm + term2 - term3)

    return Gamma


def geodesic_equation(
    h: torch.Tensor,
    h_dot: torch.Tensor,
    Gamma: torch.Tensor,
) -> torch.Tensor:
    """测地线方程：d²h^k/dt² + Γ^k_ij dh^i/dt dh^j/dt = 0。

    Args:
        h: [B, D] 当前位置
        h_dot: [B, D] 当前速度
        Gamma: [B, D, D, D] Christoffel 符号 Γ^k_ij

    Returns:
        h_ddot: [B, D] 加速度 d²h^k/dt²
    """
    # h_ddot^k = -Γ^k_ij h_dot^i h_dot^j
    # Gamma: [B, D, D, D] (k, i, j)
    # h_dot: [B, D] (i), [B, D] (j)

    # 使用 einsum: "bkij, bi, bj -> bk"
    h_ddot = -torch.einsum("bkij,bi,bj->bk", Gamma, h_dot, h_dot)

    return h_ddot


def integrate_geodesic(
    h_start: torch.Tensor,
    h_end: torch.Tensor,
    Gamma_fn,
    metric_fn=None,
    num_steps: int = 20,
    num_shooting_iters: int = 5,
    shooting_lr: float = 0.5,
) -> torch.Tensor:
    """数值积分测地线方程，计算测地线距离。

    修复说明（v2）：
        先前版本直接用直线速度初始化并放弃 shooting，返回的是欧氏长度。
        本版本实现真正的 shooting method：通过迭代调整初始速度 v0，使得
        积分终点 h(1) ≈ h_end，并用度量 g 加权计算弧长。

    测地线方程：
        d²h^k/dt² + Γ^k_{ij}(h) dh^i/dt dh^j/dt = 0

    积分（RK2 / midpoint）：
        v_mid = v + (ε/2) · a(h)
        h_mid = h + (ε/2) · v
        v ← v + ε · a(h_mid)
        h ← h + ε · v_mid

    弧长（度量加权）：
        ds = sqrt(v^T g(h) v) · dt

    Args:
        h_start: [B, D] 起点
        h_end: [B, D] 终点
        Gamma_fn: 函数 h → Gamma [B, D, D, D]
        metric_fn: 函数 h → g [B, D, D]（可选；缺省用单位矩阵）
        num_steps: 积分步数
        num_shooting_iters: shooting method 迭代次数
        shooting_lr: shooting 校正步长系数

    Returns:
        dist: [B] 测地线距离
    """
    B, D = h_start.shape
    device = h_start.device
    eps = 1.0 / num_steps

    def integrate(v0: torch.Tensor):
        """从 v0 出发积分，返回 (h_final, total_length)。"""
        h = h_start.clone()
        v = v0.clone()
        total_length = torch.zeros(B, device=device)
        for _ in range(num_steps):
            # RK2 midpoint
            a1 = geodesic_equation(h, v, Gamma_fn(h))
            v_mid = v + 0.5 * eps * a1
            h_mid = h + 0.5 * eps * v
            a2 = geodesic_equation(h_mid, v_mid, Gamma_fn(h_mid))
            v = v + eps * a2
            # 度量加权弧长
            if metric_fn is not None:
                g = metric_fn(h)  # [B, D, D]
                # ds² = v^T g v · dt²
                v_g = torch.einsum("bd,bde->be", v, g)
                ds_sq = torch.einsum("bd,bd->b", v, v_g).clamp_min(0.0)
                ds = torch.sqrt(ds_sq) * eps
            else:
                ds = torch.norm(v, dim=-1) * eps
            total_length = total_length + ds
            h = h + eps * v_mid
        return h, total_length

    # Shooting method: 调整 v0 使得 h(1) ≈ h_end
    # 初始猜测：直线速度（覆盖整个 [0,1] 区间）
    v0 = (h_end - h_start).detach().clone()
    with torch.no_grad():
        for it in range(num_shooting_iters):
            h_final, _ = integrate(v0)
            # 残差 = h_final - h_end
            residual = h_final - h_end
            # 一阶校正：v0 ← v0 - lr · residual
            # （h(1) 对 v0 的雅可比 ≈ I）
            v0 = v0 - shooting_lr * residual

    # 最终积分（带弧长计算）
    _, total_length = integrate(v0)
    return total_length
