"""度量感知消息传递 — 图神经网络（GNN）的测地线消息。

核心理念：
- 标准 GNN: m_ij = M(h_i, h_j, e_ij)，按图结构聚合
- 度量版: 消息按测地线距离 d_g(i,j) 加权衰减——
  m_ij = M(h_i, h_j, e_ij) / sqrt(g_avg_ij)
  距离越远（度量越大）的节点对，消息贡献越小

对角度量近似：每节点的度量 g_diag ∈ [N, D] 在特征维度上给出各向异性。
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing as PyGMessagePassing
from typing import Optional, Callable, Union

EPS = 1e-8


class GeodesicMessagePassing(PyGMessagePassing):
    """度量感知消息传递 — 兼容 PyG MessagePassing 接口。

    在 message() 中自动注入度量权重。
    用户仅需提供 message_fn（接收源/目标特征 + 边特征）。

    Args:
        message_fn: 消息函数 (src, dst, edge_attr) → message
        aggr: 聚合方式 ("add", "mean", "max")
        flow: 消息流向 ("source_to_target" 或 "target_to_source")
    """

    def __init__(
        self,
        message_fn: Callable,
        aggr: str = "add",
        flow: str = "source_to_target",
    ):
        super().__init__(aggr=aggr, flow=flow)
        self.message_fn = message_fn

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        g_diag: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [N, D] 节点特征
            edge_index: [2, E] 边索引
            g_diag: [N, D] 各节点的对角度量（None → 欧氏）
            edge_attr: [E, *] 边特征

        Returns:
            out: [N, D]
        """
        if g_diag is None:
            # 欧氏回退 — 直接使用 PyG MessagePassing
            return self.propagate(
                edge_index, x=x, edge_attr=edge_attr, g_src=None, g_dst=None,
            )

        self._g_diag_cache = g_diag
        return self.propagate(
            edge_index, x=x, edge_attr=edge_attr,
            g_src=g_diag, g_dst=g_diag,
        )

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        g_src_i: Optional[torch.Tensor] = None,
        g_src_j: Optional[torch.Tensor] = None,
        g_dst_i: Optional[torch.Tensor] = None,
        g_dst_j: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_i: [E, D] 目标节点特征
            x_j: [E, D] 源节点特征
            g_src_j: [E, D] 源节点度量
            g_dst_i: [E, D] 目标节点度量

        Returns:
            message: [E, D]
        """
        msg = self.message_fn(x_j, x_i, edge_attr)

        if g_src_j is not None and g_dst_i is not None:
            # 测地线权重: 1/sqrt(g_avg) — 度量大的方向消息弱
            g_avg = (g_src_j + g_dst_i) / 2.0
            w = torch.rsqrt(g_avg + EPS)
            msg = msg * w

        return msg


# ============================================================
# 便捷工厂
# ============================================================

def make_geodesic_gcn_conv(in_dim: int, out_dim: int) -> GeodesicMessagePassing:
    """创建度量感知的 GCN 风格卷积。"""
    linear = nn.Linear(in_dim, out_dim)

    def gcn_message(src: torch.Tensor, dst: torch.Tensor, edge_attr: Optional[torch.Tensor]) -> torch.Tensor:
        return linear(src)

    return GeodesicMessagePassing(gcn_message, aggr="add")


def make_geodesic_gin_conv(in_dim: int, out_dim: int) -> GeodesicMessagePassing:
    """创建度量感知的 GIN 风格卷积。"""
    mlp = nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
    )

    def gin_message(src: torch.Tensor, dst: torch.Tensor, edge_attr: Optional[torch.Tensor]) -> torch.Tensor:
        return mlp(src + dst)

    return GeodesicMessagePassing(gin_message, aggr="add")


def make_geodesic_gat_conv(in_dim: int, out_dim: int, heads: int = 1) -> GeodesicMessagePassing:
    """创建度量感知的 GAT 风格卷积（单头近似）。"""
    linear_src = nn.Linear(in_dim, out_dim * heads)
    attn = nn.Linear(2 * out_dim * heads, 1)

    def gat_message(src: torch.Tensor, dst: torch.Tensor, edge_attr: Optional[torch.Tensor]) -> torch.Tensor:
        h_src = linear_src(src)
        h_dst = linear_src(dst)
        a = torch.sigmoid(attn(torch.cat([h_src, h_dst], dim=-1)))
        return a * h_src

    return GeodesicMessagePassing(gat_message, aggr="add")
