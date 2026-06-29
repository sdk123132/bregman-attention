"""LambdaFlow 核心抽象基类。"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


class LambdaBlock(nn.Module, ABC):
    """Λ-Flow 基本块抽象基类。

    所有 Lambda 块必须实现 ``forward``，输入当前隐状态 ``h`` 和层索引 ``z``，
    返回下一层隐状态以及可选的度量张量。
    """

    @abstractmethod
    def forward(
        self,
        h: torch.Tensor,
        z: int,
        dz: float = 1.0,
    ) -> tuple:
        """前向传播。

        Args:
            h: 隐状态 ``[B, S, D]``。
            z: 层索引。
            dz: 离散化步长。

        Returns:
            (h_next, g_diag, ...) 元组。至少包含 ``h_next`` 和 ``g_diag``。
        """
        ...


class LambdaModel(nn.Module, ABC):
    """Λ-Flow 模型抽象基类。

    要求所有派生模型实现 ``forward``、``get_metric_tensor`` 和
    ``get_uncertainty`` 接口，以兼容 OOD 检测器和训练器。
    """

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_g_diag: bool = False,
    ) -> Dict[str, Any]:
        """前向传播，返回字典必须包含 ``loss``、``logits``、
        ``g_diags`` 和 ``log_vars``（当 ``return_g_diag=True`` 时）。
        """
        ...

    @abstractmethod
    def get_metric_tensor(self, input_ids: torch.Tensor) -> torch.Tensor:
        """提取输入对应的度量张量 ``g_diag``。

        Returns:
            堆叠后的 ``g_diags``，形状 ``[L, B, S, D]``。
        """
        ...

    @abstractmethod
    def get_uncertainty(self, input_ids: torch.Tensor) -> torch.Tensor:
        """提取输入对应的不确定性张量 ``log_var``。

        Returns:
            堆叠后的 ``log_vars``，形状 ``[L, B, S, D]``。
        """
        ...
