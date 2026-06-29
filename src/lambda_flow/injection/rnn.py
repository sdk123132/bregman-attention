"""Λ-Flow RNN/LSTM/GRU 架构注入执行器 (桩接口)。

蓝图要求：将 RNN Cell 替换为 CovariantRNNCell，
在每一步隐状态更新后收集 g_diag。

当前状态：接口定义完成，具体注入逻辑待实现。
"""

import torch.nn as nn
from typing import Optional

from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.core.manifold import RiemannianManifold


def inject_rnn(
    model: nn.Module,
    manifold: RiemannianManifold,
    mode: str = "probe",
    layers: Optional[list] = None,
) -> nn.Module:
    """为 RNN 模型注入 Λ-Flow 几何。

    Args:
        model: 目标 RNN（LSTM / GRU / 自定义 RNN）。
        manifold: 已初始化的 RiemannianManifold。
        mode: "probe" | "cell" | "full"。
        layers: 要注入的层索引列表。

    Returns:
        修改后的 model（原地修改）。
    """
    rule = InjectionRegistry.get("rnn")
    if rule is None:
        raise RuntimeError("No RNN injection rule registered.")

    # TODO: 遍历 model.named_modules()，识别 LSTM/GRU/RNN → 替换为 CovariantRNNCell
    # TODO: probe 模式下：在隐状态输出后插入 metric predictor hook
    return model
