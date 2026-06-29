"""度量感知归一化 — 将 Riemannian 度量融入归一化层。

- GeodesicLayerNorm: LayerNorm 后按 sqrt(g_diag) 缩放每个维度
  含义：度量大的维度"空间更宽"，信号应相应放大
- GeodesicBatchNorm1d: BatchNorm 后按通道级 g_diag 均值缩放
"""

import torch
import torch.nn as nn
from typing import Optional

EPS = 1e-8


class GeodesicLayerNorm(nn.Module):
    """度量感知 LayerNorm。

    标准流程: μ,σ ← 最后维统计 → (x-μ)/σ * γ + β
    度量版:   再乘以 sqrt(g_diag) 使度量大的维度信号增强
              再除以 mean(sqrt(g)) 保持整体尺度
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, S, D]
            g_diag: [B, S, D] 对角度量

        Returns:
            normalized: [B, S, D]
        """
        y = self.ln(x)
        if g_diag is None:
            return y

        g_sqrt = torch.sqrt(g_diag + EPS)          # [B, S, D]
        # 按度量缩放，保持全局尺度
        scale = g_sqrt / (g_sqrt.mean(dim=-1, keepdim=True) + EPS)
        return y * scale


class GeodesicBatchNorm1d(nn.Module):
    """度量感知 BatchNorm1d — 按通道级平均度量缩放。

    Args:
        num_features: 通道数
        eps, momentum, affine: 同 nn.BatchNorm1d
    """

    def __init__(self, num_features: int, eps: float = 1e-5,
                 momentum: float = 0.1, affine: bool = True):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum, affine=affine)

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, L]
            g_diag: [B, C, L] 对角度量

        Returns:
            normalized: [B, C, L]
        """
        y = self.bn(x)
        if g_diag is None:
            return y

        # 每通道平均度量 → [B, C, 1]
        g_channel_mean = 1.0 / (torch.rsqrt(g_diag + EPS).mean(dim=-1, keepdim=True) + EPS)
        return y * g_channel_mean
