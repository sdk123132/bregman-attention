"""度量感知卷积 — 将局部黎曼度量融入卷积核权重。

核心公式（对角度量 g_diag ∈ [B,C,H,W]）：
    y = Conv( g_rsqrt * x )  — 输入按度量缩放后做标准卷积
等价于在每点的切空间中缩放信号。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

EPS = 1e-8


class GeodesicConv1d(nn.Module):
    """1D 度量感知卷积。

    将输入按局部度量 sqrt(1/g) 缩放后做标准 Conv1d。
    当 g_diag ≡ 1 时退化为标准 Conv1d。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride, padding, dilation, groups, bias: 同 nn.Conv1d
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride, padding, dilation, groups, bias)

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, L]
            g_diag: [B, C, L] 对角度量（None → 欧氏回退）

        Returns:
            y: [B, C_out, L_out]
        """
        if g_diag is None:
            return self.conv(x)
        g_rsqrt = torch.rsqrt(g_diag + EPS)
        return self.conv(x * g_rsqrt)


class GeodesicConv2d(nn.Module):
    """2D 度量感知卷积。

    Args:
        in_channels, out_channels, kernel_size: 同 nn.Conv2d
        stride, padding, dilation, groups, bias: 同 nn.Conv2d
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride, padding, dilation, groups, bias)

    def forward(self, x: torch.Tensor, g_diag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
            g_diag: [B, C, H, W] 对角度量

        Returns:
            y: [B, C_out, H_out, W_out]
        """
        if g_diag is None:
            return self.conv(x)
        g_rsqrt = torch.rsqrt(g_diag + EPS)
        return self.conv(x * g_rsqrt)
