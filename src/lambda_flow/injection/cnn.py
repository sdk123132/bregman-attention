"""Λ-Flow CNN 架构注入执行器 (桩接口)。

蓝图要求：在卷积层前/后插入 MetricPredictor，
将 Conv2d 替换为 GeodesicConv2D，
将 Pooling 替换为 GeodesicPooling。

当前状态：接口定义完成，具体注入逻辑待实现。
"""

import torch.nn as nn
from typing import Optional

from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.core.manifold import RiemannianManifold


def inject_cnn(
    model: nn.Module,
    manifold: RiemannianManifold,
    mode: str = "probe",
    layers: Optional[list] = None,
) -> nn.Module:
    """为 CNN 模型注入 Λ-Flow 几何。

    Args:
        model: 目标 CNN（ResNet / ConvNeXt 等）。
        manifold: 已初始化的 RiemannianManifold。
        mode: "probe" | "conv" | "full"。
        layers: 要注入的层索引列表。

    Returns:
        修改后的 model（原地修改）。
    """
    rule = InjectionRegistry.get("cnn")
    if rule is None:
        raise RuntimeError("No CNN injection rule registered.")

    # TODO: 遍历 model.named_modules()，识别 Conv2d → 替换为 GeodesicConv2D
    # TODO: 识别 Pooling 层 → 替换为 GeodesicPooling
    # TODO: probe 模式下：在卷积层后插入 metric predictor hook
    return model
