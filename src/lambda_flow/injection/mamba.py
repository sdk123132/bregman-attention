"""Λ-Flow Mamba/SSM 架构注入执行器 (桩接口)。

蓝图要求：将 SSM 状态更新替换为协变版本（CovariantSSM），
在状态空间卷积中使用测地线加权。

当前状态：接口定义完成，具体注入逻辑待实现。
"""

import torch.nn as nn
from typing import Optional

from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.core.manifold import RiemannianManifold


def inject_mamba(
    model: nn.Module,
    manifold: RiemannianManifold,
    mode: str = "probe",
    layers: Optional[list] = None,
) -> nn.Module:
    """为 Mamba/SSM 模型注入 Λ-Flow 几何。

    Args:
        model: 目标 Mamba 模型（MambaBlock / 自定义 SSM）。
        manifold: 已初始化的 RiemannianManifold。
        mode: "probe" | "ssm" | "full"。
        layers: 要注入的层索引列表。

    Returns:
        修改后的 model（原地修改）。
    """
    rule = InjectionRegistry.get("mamba")
    if rule is None:
        raise RuntimeError("No Mamba injection rule registered.")

    # TODO: 遍历 model.named_modules()，识别 SSM 核心 → 替换为 CovariantSSM
    # TODO: probe 模式下：在隐状态输出后插入 metric predictor hook
    return model
