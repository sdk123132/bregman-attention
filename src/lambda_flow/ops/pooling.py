"""度量感知池化 — 局部度量加权的聚合。

对角度量下：
- AvgPool:  加权平均，权重 = 1/g_diag（度量越大的区域贡献越小）
- MaxPool:  标准最大值（对度量缩放不敏感，保持原样）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

EPS = 1e-8


class GeodesicAvgPool1d(nn.Module):
    """1D 度量感知平均池化 — 按局部度量加权。

    Args:
        kernel_size, stride, padding: 同 nn.AvgPool1d
    """

    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, L]
            g_diag: [B, C, L] 对角度量

        Returns:
            pooled: [B, C, L_out]
        """
        if g_diag is None:
            return F.avg_pool1d(x, self.kernel_size, self.stride, self.padding)

        # 度量加权的平均：Σ (x/g) / Σ (1/g)  → 度量大的区域权重小
        w = 1.0 / (g_diag + EPS)
        xw = x * w
        sum_xw = F.avg_pool1d(xw, self.kernel_size, self.stride, self.padding)
        sum_w = F.avg_pool1d(w, self.kernel_size, self.stride, self.padding)
        return sum_xw / (sum_w + EPS) * self.kernel_size


class GeodesicAvgPool2d(nn.Module):
    """2D 度量感知平均池化。

    Args:
        kernel_size, stride, padding: 同 nn.AvgPool2d
    """

    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        if g_diag is None:
            return F.avg_pool2d(x, self.kernel_size, self.stride, self.padding)

        w = 1.0 / (g_diag + EPS)
        xw = x * w
        sum_xw = F.avg_pool2d(xw, self.kernel_size, self.stride, self.padding)
        sum_w = F.avg_pool2d(w, self.kernel_size, self.stride, self.padding)
        return sum_xw / (sum_w + EPS) * (self.kernel_size * self.kernel_size)
