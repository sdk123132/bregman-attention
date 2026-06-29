"""Λ-Flow MetricTensor — 携带度量的张量。

MetricTensor 是 Λ-Flow 的计算原子。它包装了一个 torch.Tensor 和一个局部度量 g，
使得所有距离/内积运算自动使用测地线版本。

v3: 引入模块级 EPS 常量。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Union

EPS = 1e-8


class MetricTensor:
    """携带局部黎曼度量的张量。

    每个 MetricTensor 包含两个字段：
    - data: [B, S, D] 隐藏状态
    - metric: [B, S, D] 对角度量 g_diag = 1 + λσ²（MVP）或扩展为 [B, S, D, D] 全度量

    算术运算委托给 ``data``，但距离/内积运算使用度量加权版本。
    """

    __slots__ = ("data", "metric", "_is_diagonal")

    def __init__(
        self,
        data: torch.Tensor,
        metric: Optional[torch.Tensor] = None,
        lambda_scale: float = 0.0,
    ):
        self.data = data
        self._is_diagonal = True

        if metric is None:
            self.metric = torch.ones_like(data)
        else:
            self.metric = metric
            if metric.ndim == 3:  # [B, S, D] → diagonal
                self._is_diagonal = True
            elif metric.ndim == 4:  # [B, S, D, D] → full
                self._is_diagonal = False
            else:
                raise ValueError(f"metric must be 3D or 4D, got {metric.ndim}D")

    # ---- 属性 ----

    @property
    def shape(self):
        return self.data.shape

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def requires_grad(self):
        return self.data.requires_grad

    def size(self, dim=None):
        return self.data.size(dim)

    # ---- 度量运算 ----

    def g_sqrt(self) -> torch.Tensor:
        """返回 sqrt(g_diag)，用于 Q/K 加权。"""
        return torch.sqrt(self.metric + EPS)

    def g_inv_sqrt(self) -> torch.Tensor:
        """返回 1/sqrt(g_diag)。"""
        return torch.rsqrt(self.metric + EPS)

    def weighted_norm(self, x: torch.Tensor) -> torch.Tensor:
        """计算 ‖x‖_g² = Σ_μ x_μ² / g_μμ（对角近似）。"""
        if self._is_diagonal:
            return (x * x / (self.metric + EPS)).sum(dim=-1)
        raise NotImplementedError("Full metric norm not yet implemented")

    def geodesic_distance(self, other: MetricTensor) -> torch.Tensor:
        """测地线距离 d_g(self, other)。

        对角近似：d_g² = Σ_μ Δh_μ² / g_μμ，其中 Δh = self - other。
        """
        delta = self.data - other.data  # [B, S, D]
        if self._is_diagonal:
            g_avg = (self.metric + other.metric) / 2.0
            return torch.sqrt((delta * delta / (g_avg + EPS)).sum(dim=-1))
        raise NotImplementedError("Full metric geodesic not yet implemented")

    def weighted_dot(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """度量加权内积：q @ diag(1/g) @ k^T（用于注意力分数）。

        Args:
            q: [B, H, S, d_head] 或 [B, S, D]
            k: [B, H, S, d_head] 或 [B, S, D]

        Returns:
            weighted dot product of same shape as q @ k^T
        """
        g_sqrt = self.g_sqrt()  # [B, S, D]
        ndim = q.ndim
        if ndim == 4:  # [B, H, S, d_head]
            B, H, S, d = q.shape
            g_s = g_sqrt.view(B, 1, S, d)
            q_w = q / (g_s + EPS)
            k_w = k / (g_s + EPS)
        else:  # [B, S, D]
            q_w = q / (g_sqrt + EPS)
            k_w = k / (g_sqrt + EPS)
        return torch.matmul(q_w, k_w.transpose(-2, -1))

    # ---- 曲率相关 ----

    def local_curvature_estimate(self, h_prev: torch.Tensor) -> torch.Tensor:
        """估计局部截面曲率（对角度量近似）。

        κ_μ ≈ (λ/2) · ∂²σ²_μ / ∂(h^μ)²。用二阶差分近似。

        Args:
            h_prev: 上一层隐藏状态 [B, S, D]

        Returns:
            局部截面曲率估计 [B, S, D]
        """
        sigma_sq = self.metric - 1.0
        delta_h_sq = (self.data - h_prev) ** 2
        curvature_est = sigma_sq / (delta_h_sq + EPS)
        return curvature_est

    # ---- 魔术方法（委托给 data） ----

    def __add__(self, other):
        if isinstance(other, MetricTensor):
            return MetricTensor(self.data + other.data, self.metric)
        return MetricTensor(self.data + other, self.metric)

    def __sub__(self, other):
        if isinstance(other, MetricTensor):
            return MetricTensor(self.data - other.data, self.metric)
        return MetricTensor(self.data - other, self.metric)

    def __mul__(self, other):
        if isinstance(other, MetricTensor):
            return MetricTensor(self.data * other.data, self.metric)
        return MetricTensor(self.data * other, self.metric)

    def __truediv__(self, other):
        if isinstance(other, MetricTensor):
            return MetricTensor(self.data / (other.data + EPS), self.metric)
        return MetricTensor(self.data / (other + EPS), self.metric)

    def __repr__(self):
        return f"MetricTensor(shape={list(self.shape)}, metric_range=[{self.metric.min():.3f}, {self.metric.max():.3f}])"

    def detach(self) -> MetricTensor:
        return MetricTensor(self.data.detach(), self.metric.detach())

    def to(self, *args, **kwargs):
        return MetricTensor(self.data.to(*args, **kwargs), self.metric.to(*args, **kwargs))

    def numpy(self):
        return self.data.detach().cpu().numpy()
