"""Λ-Flow 测地线注意力运算 (ops/attention.py)。

蓝图要求：将 attention/ 目录的核心实现迁移到 ops/attention.py。
当前为重新导出层，保持与 attention/ 目录的向后兼容。
"""

from lambda_flow.attention.geodesic_attention import (
    GeodesicAttention,
    copy_gpt2_attention_weights,
)
from lambda_flow.attention.geodesic_attention_v2 import (
    GeodesicAttentionV2,
    copy_gpt2_weights_v2,
)
from lambda_flow.attention.sparse_geodesic_attention import SparseGeodesicAttention
from lambda_flow.attention.low_rank_geodesic_attention import LowRankGeodesicAttention

__all__ = [
    "GeodesicAttention",
    "GeodesicAttentionV2",
    "SparseGeodesicAttention",
    "LowRankGeodesicAttention",
    "copy_gpt2_attention_weights",
    "copy_gpt2_weights_v2",
]
