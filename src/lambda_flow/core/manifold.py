"""Λ-Flow RiemannianManifold — 表示流形 (ℳ, g)。

这是框架最核心的抽象。流形对象封装度量预测器并提供所有几何运算。

v3: 移除未使用的 _cache。
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass

from lambda_flow.core.metric_tensor import MetricTensor
from lambda_flow.metric.heteroscedastic import (
    HeteroscedasticPredictor,
    DiagonalMetricPredictor,
)


class RiemannianManifold:
    """黎曼流形 (ℳ, g)。

    每个 Manifold 实例捆绑了一个度量预测器和其架设的张量空间维度。
    提供了测地线、曲率、平行传输等几何原语。
    """

    def __init__(
        self,
        dim: int,
        lambda_scale: float = 0.01,
        metric_predictor: Optional[nn.Module] = None,
        predictor_hidden_dim: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        self.dim = dim
        self.lambda_scale = lambda_scale
        self.device = device

        if metric_predictor is not None:
            self.metric_fn = metric_predictor
        else:
            self.metric_fn = DiagonalMetricPredictor(
                dim=dim,
                hidden_dim=predictor_hidden_dim,
                lambda_scale=lambda_scale,
            )

    # ---- 度量 ----

    def metric(self, x: torch.Tensor) -> torch.Tensor:
        """计算点 x 处的对角度量 g_diag。

        Args:
            x: [B, S, D] 隐藏状态

        Returns:
            g_diag: [B, S, D] 对角度量
        """
        if self.lambda_scale == 0.0:
            return torch.ones_like(x)

        g_diag, mu, log_var, sigma_sq = self.metric_fn(x)
        return g_diag

    def metric_tensor(self, x: torch.Tensor) -> MetricTensor:
        """返回带度量的 MetricTensor。

        Args:
            x: [B, S, D] 隐藏状态

        Returns:
            MetricTensor(data=x, metric=g_diag)
        """
        g = self.metric(x)
        return MetricTensor(x, g)

    # ---- 测地线 ----

    def geodesic(
        self,
        p: torch.Tensor,
        q: torch.Tensor,
        g_p: Optional[torch.Tensor] = None,
        g_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """测地线距离 d_g(p, q)。

        Args:
            p, q: [B, S, D]
            g_p, g_q: 对应度量（可选）

        Returns:
            distances: [B, S] 成对距离
        """
        from lambda_flow.geometry.geodesic import geodesic_distance_diagonal
        if g_p is None:
            g_p = self.metric(p)
        if g_q is None:
            g_q = self.metric(q)
        return geodesic_distance_diagonal(p, q, g_p, g_q)

    def pairwise_geodesic(self, x: torch.Tensor) -> torch.Tensor:
        """序列中所有 token 对的距离矩阵。

        Args:
            x: [B, S, D]

        Returns:
            D: [B, S, S]
        """
        from lambda_flow.geometry.geodesic import pairwise_geodesic_matrix
        g = self.metric(x)
        return pairwise_geodesic_matrix(x, g)

    # ---- 映射 ----

    def exp_map(self, p: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        """指数映射 Exp_p(v)。"""
        from lambda_flow.geometry.geodesic import exp_map_diagonal
        if g is None:
            g = self.metric(p)
        return exp_map_diagonal(p, v, g)

    def log_map(self, p: torch.Tensor, q: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        """对数映射 Log_p(q)。"""
        from lambda_flow.geometry.geodesic import log_map_diagonal
        if g is None:
            g = self.metric(p)
        return log_map_diagonal(p, q, g)

    def parallel_transport(
        self,
        v: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
    ) -> torch.Tensor:
        """平行传输 v 从 T_pℳ 到 T_qℳ。"""
        from lambda_flow.geometry.geodesic import parallel_transport_diagonal
        g_p = self.metric(p)
        g_q = self.metric(q)
        return parallel_transport_diagonal(v, p, q, g_p, g_q)

    # ---- 曲率 ----

    def curvature(
        self,
        x: torch.Tensor,
        compute_sectional: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """计算 x 处的全部曲率。

        Returns:
            dict: 'scalar', 'ricci_diag', 'ricci_mean', 'ricci_max', 'compress_ratio'
        """
        from lambda_flow.geometry.curvature import curvature_report
        g = self.metric(x)
        return curvature_report(g, self.lambda_scale, compute_sectional)

    def scalar_curvature(self, x: torch.Tensor) -> torch.Tensor:
        """标量曲率 R(x)。"""
        return self.curvature(x)["scalar"]

    def compress_ratio(self, x: torch.Tensor) -> float:
        """被压缩的 token 比例（R ≈ 0）。"""
        return self.curvature(x)["compress_ratio"]

    # ---- GSO 相关 ----

    def bgo_step(
        self,
        population: torch.Tensor,
        fitness: torch.Tensor,
        D: float = 0.1,
        b: float = 1.0,
    ) -> torch.Tensor:
        """BGO 一步：从当前种群生成下一步。"""
        N, dim = population.shape
        device = population.device
        best_idx = fitness.argmin()
        best = population[best_idx]

        l = torch.rand(N, device=device)
        theta = 2 * torch.pi * l
        radius = D * torch.exp(b * l)

        rand_dirs = torch.randn(N, dim, device=device)
        rand_dirs = rand_dirs / (rand_dirs.norm(dim=-1, keepdim=True) + 1e-8)

        steps = radius.unsqueeze(-1) * torch.cos(theta).unsqueeze(-1) * rand_dirs
        new_pop = best.unsqueeze(0) + steps

        return new_pop

    def rso_step(
        self,
        population: torch.Tensor,
        velocities: torch.Tensor,
        personal_best: torch.Tensor,
        personal_best_fitness: torch.Tensor,
        global_best: torch.Tensor,
        omega_0: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        kappa_max: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """RSO 一步：曲率自适应的粒子更新。"""
        N, dim = population.shape
        device = population.device

        x_batch = population.unsqueeze(0)
        curv = self.scalar_curvature(x_batch).squeeze(0).squeeze(-1)
        kappa = torch.clamp(curv.abs(), 0, kappa_max)

        omega = omega_0 * (1 - kappa / (kappa_max + 1e-8))

        r1 = torch.rand(N, 1, device=device)
        r2 = torch.rand(N, 1, device=device)

        new_v = (
            omega.unsqueeze(-1) * velocities +
            c1 * r1 * (personal_best - population) +
            c2 * r2 * (global_best.unsqueeze(0) - population)
        )

        new_pop = population + new_v
        return new_pop, new_v

    def pareto_front_curvature(
        self,
        points: torch.Tensor,
        f1: torch.Tensor,
        f2: torch.Tensor,
    ) -> float:
        """估计 Pareto 前沿的测地线曲率（T7 m=2）。"""
        idx = f1.argsort()
        pts = points[idx]
        v1 = f1[idx]
        v2 = f2[idx]

        if len(pts) < 3:
            return 0.0

        tangents = pts[1:] - pts[:-1]
        tangent_norms = tangents.norm(dim=-1) + 1e-8
        tangents = tangents / tangent_norms.unsqueeze(-1)

        dT = tangents[1:] - tangents[:-1]
        curv_local = dT.norm(dim=-1) / (tangent_norms[1:] + 1e-8)

        R_ambient = self.scalar_curvature(pts.unsqueeze(0)).squeeze(0).squeeze(-1)
        R_front = R_ambient[1:-1]

        kappa_P = (curv_local.mean() - R_front.mean()).item()
        return kappa_P


def make_euclidean(dim: int) -> RiemannianManifold:
    """创建 λ=0 的欧氏流形。"""
    return RiemannianManifold(dim=dim, lambda_scale=0.0)
