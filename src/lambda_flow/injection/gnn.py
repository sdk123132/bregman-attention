"""Λ-Flow GNN 架构注入执行器 (桩接口)。

蓝图要求：将消息传递层替换为 GeodesicMessagePassing，
使用节点间测地线距离作为边权重。

当前状态：接口定义完成，具体注入逻辑待实现。
"""

import torch.nn as nn
from typing import Optional

from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.core.manifold import RiemannianManifold


def inject_gnn(
    model: nn.Module,
    manifold: RiemannianManifold,
    mode: str = "probe",
    layers: Optional[list] = None,
) -> nn.Module:
    """为 GNN 模型注入 Λ-Flow 几何。

    Args:
        model: 目标 GNN（GCN / GAT / GraphSAGE 等）。
        manifold: 已初始化的 RiemannianManifold。
        mode: "probe" | "message_passing" | "full"。
        layers: 要注入的层索引列表。

    Returns:
        修改后的 model（原地修改）。
    """
    rule = InjectionRegistry.get("gnn")
    if rule is None:
        raise RuntimeError("No GNN injection rule registered.")

    # TODO: 遍历 model.named_modules()，识别 MessagePassing 层 → 替换为 GeodesicMessagePassing
    # TODO: probe 模式下：在节点特征后插入 metric predictor hook
    return model
