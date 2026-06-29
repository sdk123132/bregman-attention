"""Λ-Flow 几何运算库 (Geometric Operation Primitives).

为每个标准 PyTorch 算子提供度量感知变体。
所有算子接收 (x, g_diag) 对并返回度量加权的输出。
"""

from lambda_flow.ops.convolution import GeodesicConv1d, GeodesicConv2d
from lambda_flow.ops.pooling import GeodesicAvgPool1d, GeodesicAvgPool2d
from lambda_flow.ops.normalization import GeodesicLayerNorm, GeodesicBatchNorm1d
from lambda_flow.ops.recurrence import GeodesicLSTMCell, GeodesicGRUCell

try:
    from lambda_flow.ops.message_passing import GeodesicMessagePassing
except ImportError as _e:
    class GeodesicMessagePassing:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "GeodesicMessagePassing requires torch_geometric. "
                "Install: pip install torch-geometric"
            ) from _e

__all__ = [
    "GeodesicConv1d",
    "GeodesicConv2d",
    "GeodesicAvgPool1d",
    "GeodesicAvgPool2d",
    "GeodesicLayerNorm",
    "GeodesicBatchNorm1d",
    "GeodesicLSTMCell",
    "GeodesicGRUCell",
    "GeodesicMessagePassing",
]
