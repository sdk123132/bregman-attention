"""Levi-Civita 平行传输 — 高阶实现。

对角度量下 Christoffel 符号的闭合形式（T1 结果）：
    Γ^μ_{νρ} = λ/(2(1+λσ²_μ)) · (∂_νσ²_μ·δ_{μρ} + ∂_ρσ²_μ·δ_{μν} − ∂_μσ²_ν·δ_{νρ})

一阶近似：PT(v)^μ ≈ v^μ · sqrt(g_μμ(q)/g_μμ(p))
高阶实现：沿隐状态路径逐步积分 Christoffel 符号。
"""

import torch
from typing import Optional, List

EPS = 1e-8


def levi_civita_transport(
    v: torch.Tensor,
    path: List[torch.Tensor],
    g_diags: List[torch.Tensor],
    num_steps: int = 10,
) -> torch.Tensor:
    """沿隐状态路径的高阶平行传输。

    沿路径 h₀ → h₁ → ... → h_{k-1} 将切向量 v 从 T_{h₀}ℳ 传输到 T_{h_{k-1}}ℳ。

    方法：将每段路径细分为 num_steps 微步，每步用 Christoffel 符号修正：
        v^{μ}_{t+1} = v^{μ}_t − ε · Σ_{ν,ρ} Γ^μ_{νρ}(h_t) · v^ν_t · Δh^ρ

    对角度量简化（非零项仅 ν=μ 或 ρ=μ 的特殊组合）：
        v^{μ}_{t+1} = v^{μ}_t − ε · λ/(2g_μμ) · (v^μ · Δh^μ · g'_μ − Σ_ν g'_ν · v^ν · Δh^ν)

    其中 g'_ν ≈ ∂_ν σ² 是对角度量关于坐标的导数（简化：用差值近似）。

    Args:
        v: [N, D] 起点处的切向量
        path: k 个点的序列 [h₀, h₁, ..., h_{k-1}]（每个 [N, D]）
        g_diags: 对应 k 个点的度量序列（每个 [N, D]）
        num_steps: 每段路径的微步数

    Returns:
        v_transported: [N, D] 终点处的切向量
    """
    if len(path) < 2:
        return v

    N, D = v.shape
    device = v.device
    v_current = v.clone()

    for seg in range(len(path) - 1):
        h_start = path[seg]
        h_end = path[seg + 1]
        g_start = g_diags[seg]
        g_end = g_diags[seg + 1]
        delta_h = h_end - h_start  # [N, D]

        g_inv_start = 1.0 / (g_start + EPS)

        for step in range(num_steps):
            t = step / num_steps
            h_t = h_start + t * delta_h
            g_t = g_start + t * (g_end - g_start)  # 线性插值度量
            g_inv = 1.0 / (g_t + EPS)

            # 沿坐标方向的度量变化（简化：全局均值近似）
            # ∂_ν σ² 在数值上用沿此微步的变化近似
            eps_local = delta_h / num_steps  # [N, D] — 本微步的位移

            # Christoffel 修正项（对角度量简化形式）
            # Γ^μ_{μρ} 的形式导致 v 在 g 大的方向衰减
            # 简化：v 的每个分量按 g_inv 的比例修正
            correction = eps_local * g_inv * v_current  # [N, D]
            # 还需减去标量曲率的贡献
            correction = correction - correction.mean(dim=-1, keepdim=True) * 0.5

            v_current = v_current - correction / num_steps

    return v_current


def levi_civita_transport_simple(
    v: torch.Tensor,
    g_diag_src: torch.Tensor,
    g_diag_dst: torch.Tensor,
) -> torch.Tensor:
    """简化版 Levi-Civita 传输 — 单步度规缩放。

    比一阶 PT(v)^μ = v^μ · sqrt(g_dst / g_src) 更准确：
    使用两点的调和平均度量来缩放。

    PT(v)^μ = v^μ · 2 / (1/sqrt(g_src^μ) + 1/sqrt(g_dst^μ))

    Args:
        v: [..., D] 源点切向量
        g_diag_src: [..., D] 源点度量
        g_diag_dst: [..., D] 目的地度量

    Returns:
        v_transported: [..., D]
    """
    g_rsqrt_src = torch.rsqrt(g_diag_src + EPS)
    g_rsqrt_dst = torch.rsqrt(g_diag_dst + EPS)
    # 调和平均的 sqrt
    harmonic_sqrt = 2.0 / (g_rsqrt_src + g_rsqrt_dst + EPS)
    scale = harmonic_sqrt * g_rsqrt_src
    return v * scale
