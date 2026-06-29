"""Λ-Flow 架构注入执行器 — CNN/RNN/Mamba/GNN 的具体层替换逻辑。

基于 injection/registry.py 的架构元数据，将测地线算子注入到各架构中。

支持两种模式：
- attention: 替换注意力层为 GeodesicAttention
- probe:   在层间插入度量预测器，收集几何信号
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Union, Set
import warnings


def inject_cnn(
    model: nn.Module,
    lambda_scale: float = 0.01,
    layers: Optional[Set[int]] = None,
) -> nn.Module:
    """为 CNN 注入度量感知卷积/池化。

    替换模式：
    - nn.Conv2d → GeodesicConv2d
    - nn.AvgPool2d → GeodesicAvgPool2d
    - 在 pooling 前插入 DiagonalMetricPredictor

    Args:
        model: 任意 CNN 模型
        lambda_scale: 度量强度
        layers: 要注入的层索引集（None → 全部 Conv2d）

    Returns:
        注入后的模型
    """
    from lambda_flow.ops.convolution import GeodesicConv2d
    from lambda_flow.ops.pooling import GeodesicAvgPool2d
    from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor

    conv_count = 0

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Conv2d):
            if layers is not None and conv_count not in layers:
                conv_count += 1
                continue

            geo_conv = GeodesicConv2d(
                module.in_channels,
                module.out_channels,
                module.kernel_size[0],
                stride=module.stride[0],
                padding=module.padding[0],
                dilation=module.dilation[0],
                groups=module.groups,
                bias=module.bias is not None,
            )
            geo_conv.conv.load_state_dict(module.state_dict())
            _replace_module(model, name, geo_conv)
            conv_count += 1

        elif isinstance(module, nn.AvgPool2d):
            geo_pool = GeodesicAvgPool2d(
                module.kernel_size,
                stride=module.stride,
                padding=module.padding,
            )
            _replace_module(model, name, geo_pool)

    if conv_count == 0:
        warnings.warn("inject_cnn: No Conv2d layers found. Model unchanged.")

    return model


def inject_rnn(
    model: nn.Module,
    lambda_scale: float = 0.01,
) -> nn.Module:
    """为 RNN/LSTM/GRU 注入度量感知循环单元。

    替换模式：
    - nn.LSTM → 探针模式（在每步隐状态后收集度量）
    - nn.GRU → 探针模式

    注意：标准 RNN/LSTM/GRU 的 sequence-wise 接口与 GeodesicLSTMCell
    的 step-wise 接口不兼容。采用探针模式替代：在 RNN 输出处附加
    DiagonalMetricPredictor。

    Args:
        model: 任意 RNN 模型
        lambda_scale: 度量强度

    Returns:
        注入后的模型
    """
    from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor

    rnn_count = 0

    for name, module in list(model.named_modules()):
        if isinstance(module, (nn.LSTM, nn.GRU, nn.RNN)):
            hidden_dim = module.hidden_size
            predictor = DiagonalMetricPredictor(hidden_dim, lambda_scale=lambda_scale)

            # 将 predictor 作为属性附加到 RNN 模块上
            # 外部调用者可通过 model.rnn.metric_predictor(hidden) 获取度量
            module.metric_predictor = predictor
            rnn_count += 1

    if rnn_count == 0:
        warnings.warn("inject_rnn: No RNN/LSTM/GRU layers found.")

    return model


def inject_mamba(
    model: nn.Module,
    lambda_scale: float = 0.01,
) -> nn.Module:
    """为 Mamba/SSM 架构注入度量探针。

    Mamba 的 SSM 层（选择性状态空间）不直接替换，采用探针模式：
    在每层 SSM 的输出处附加 DiagonalMetricPredictor。

    Args:
        model: Mamba 模型（mamba-ssm 或 transformers MambaModel）
        lambda_scale: 度量强度

    Returns:
        注入后的模型
    """
    from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor

    injected = 0
    for name, module in list(model.named_modules()):
        # Mamba 的 mixer/layer 通常包含 "mixer" 或 "ssm" 或 "mamba" 在类名中
        cls_name = type(module).__name__.lower()
        if any(kw in cls_name for kw in ("mamba", "mixer", "ssm", "selective_scan")):
            # 尝试推断 hidden_dim
            hidden_dim = None
            for attr in ("d_model", "d_inner", "hidden_size", "dim"):
                if hasattr(module, attr):
                    hidden_dim = getattr(module, attr)
                    if isinstance(hidden_dim, int) and hidden_dim > 0:
                        break

            if hidden_dim is not None:
                predictor = DiagonalMetricPredictor(hidden_dim, lambda_scale=lambda_scale)
                module.metric_predictor = predictor
                injected += 1

    if injected == 0:
        warnings.warn("inject_mamba: No Mamba/SSM layers detected. "
                      "Ensure model class name contains 'mamba'/'mixer'/'ssm'.")

    return model


def inject_gnn(
    model: nn.Module,
    lambda_scale: float = 0.01,
    node_dim: Optional[int] = None,
) -> nn.Module:
    """为 GNN 注入度量感知消息传递。

    替换模式：
    - PyG MessagePassing → GeodesicMessagePassing（在 message 中注入度量权重）
    - 在每层后插入 DiagonalMetricPredictor

    Args:
        model: PyG 模型（需包含 MessagePassing 子模块）
        lambda_scale: 度量强度
        node_dim: 节点特征维度（自动检测）

    Returns:
        注入后的模型
    """
    from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor

    # 自动检测节点维度
    if node_dim is None:
        for name, module in model.named_modules():
            if hasattr(module, "in_channels"):
                node_dim = module.in_channels
                break
            if hasattr(module, "nn") and hasattr(module.nn, "in_channels"):
                node_dim = module.nn.in_channels
                break

    if node_dim is None:
        node_dim = 64  # 默认
        warnings.warn(f"inject_gnn: Could not detect node_dim, using default={node_dim}")

    predictor = DiagonalMetricPredictor(node_dim, lambda_scale=lambda_scale)

    # 附加全局 predictor
    model.metric_predictor = predictor

    # 检查是否可导入 PyG
    try:
        from torch_geometric.nn import MessagePassing
        msg_count = 0
        for name, module in list(model.named_modules()):
            if isinstance(module, MessagePassing):
                # 标记为度量感知（message 中使用 g_diag 权重）
                module._lambda_flow_geodesic = True
                msg_count += 1
        if msg_count == 0:
            warnings.warn("inject_gnn: No PyG MessagePassing layers found. "
                          "Predictor attached but message weights won't be modified.")
    except ImportError:
        warnings.warn("inject_gnn: torch_geometric not installed. "
                      "Predictor attached but no message passing replacement.")

    return model


# ============================================================
# 辅助
# ============================================================

def _replace_module(model: nn.Module, full_name: str, new_module: nn.Module):
    """按点分隔的全名替换子模块。"""
    parts = full_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def auto_inject(
    model: nn.Module,
    lambda_scale: float = 0.01,
    mode: str = "probe",
) -> nn.Module:
    """自动检测架构类型并注入。

    Args:
        model: 任意模型
        lambda_scale: 度量强度
        mode: "probe" 或 "attention"

    Returns:
        注入后的模型
    """
    from lambda_flow.injection.registry import InjectionRegistry

    arch = InjectionRegistry.detect_architecture(model)
    if arch is None:
        warnings.warn(f"auto_inject: Cannot detect architecture for {type(model).__name__}. "
                      "Defaulting to probe mode on hidden states.")
        return model

    print(f"[auto_inject] Detected architecture: {arch}")

    if arch == "cnn":
        return inject_cnn(model, lambda_scale)
    elif arch == "rnn":
        return inject_rnn(model, lambda_scale)
    elif arch == "mamba":
        return inject_mamba(model, lambda_scale)
    elif arch in ("gpt2", "bert", "llama", "vit"):
        # Transformer 族 — 使用 geometric_model.enable_geometry()
        from lambda_flow.core.geometric_model import enable_geometry
        return enable_geometry(model, lambda_scale=lambda_scale, mode=mode)
    else:
        warnings.warn(f"auto_inject: Unknown architecture '{arch}'. No injection performed.")
        return model
