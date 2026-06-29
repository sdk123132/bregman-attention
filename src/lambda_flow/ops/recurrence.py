"""度量感知循环单元 — 黎曼流形上的 LSTM/GRU。

核心设计：门控操作在切空间中（欧氏），状态更新在流形上（exp_map）。
对角度量近似下，exp_map 为一阶，通过 Christoffel 修正增强。

用于：文本序列建模、时间序列预测
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

EPS = 1e-8


class GeodesicLSTMCell(nn.Module):
    """度量感知 LSTM 单元 — 隐藏状态在黎曼流形上演化。

    标准 LSTM:
        i,f,g,o = σ/σ/tanh/tanh(W @ [x, h] + b)
        c' = f*c + i*g
        h' = o * tanh(c')

    度量版:
        门控在切空间计算（输入 x 按 g_rsqrt 缩放）
        h' = h + o * tanh(c') — 保持流形结构

    Args:
        input_size: 输入特征维度
        hidden_size: 隐藏状态维度
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.gate = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        g_diag_x: Optional[torch.Tensor] = None,
        g_diag_h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: [B, input_size] 当前输入
            state: (h, c) 上一时刻的隐藏状态和细胞状态
            g_diag_x: [B, input_size] x 处的度量
            g_diag_h: [B, hidden_size] h 处的度量

        Returns:
            (h_new, (h_new, c_new))
        """
        h_prev, c_prev = state

        # 门控在切空间计算 — 输入按度量缩放
        if g_diag_x is not None:
            x_w = x * torch.rsqrt(g_diag_x + EPS)
        else:
            x_w = x

        if g_diag_h is not None:
            h_w = h_prev * torch.rsqrt(g_diag_h + EPS)
        else:
            h_w = h_prev

        gates = self.gate(torch.cat([x_w, h_w], dim=-1))
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c_prev + i * g
        # 状态更新：在流形上的"步进"（一阶 exp_map）
        delta_h = o * torch.tanh(c_new)
        # 度量缩放：度量大的维度步子小
        if g_diag_h is not None:
            delta_h = delta_h / (torch.sqrt(g_diag_h + EPS))
        h_new = h_prev + delta_h

        return h_new, (h_new, c_new)


class GeodesicGRUCell(nn.Module):
    """度量感知 GRU 单元。

    标准 GRU:
        r,z = σ(W @ [x, h])
        n = tanh(W @ [x, r*h])
        h' = (1-z)*n + z*h

    度量版: 输入/隐藏按度量缩放后计算门控。

    Args:
        input_size: 输入特征维度
        hidden_size: 隐藏状态维度
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.gate_rz = nn.Linear(input_size + hidden_size, 2 * hidden_size)
        self.candidate = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        g_diag_x: Optional[torch.Tensor] = None,
        g_diag_h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, input_size]
            h_prev: [B, hidden_size]
            g_diag_x: [B, input_size]
            g_diag_h: [B, hidden_size]

        Returns:
            h_new: [B, hidden_size]
        """
        if g_diag_x is not None:
            x_w = x * torch.rsqrt(g_diag_x + EPS)
        else:
            x_w = x

        if g_diag_h is not None:
            h_w = h_prev * torch.rsqrt(g_diag_h + EPS)
        else:
            h_w = h_prev

        rz = torch.sigmoid(self.gate_rz(torch.cat([x_w, h_w], dim=-1)))
        r, z = rz.chunk(2, dim=-1)

        n = torch.tanh(self.candidate(torch.cat([x_w, r * h_w], dim=-1)))
        h_new = (1 - z) * n + z * h_prev

        return h_new
