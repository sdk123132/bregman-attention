"""Λ-Flow Transformer 架构注入执行器。

将 Λ-Flow 几何能力注入到 Transformer 模型（GPT-2、BERT、LLaMA 等）。
支持两种模式：
    - "probe": 仅插入 metric predictor，不修改运算（适用于所有 Transformer）。
    - "attention": 替换注意力为 GeodesicAttention（适用于 GPT-2 风格 decoder-only）。
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional

from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.core.manifold import RiemannianManifold
from lambda_flow.core.metric_tensor import MetricTensor
from lambda_flow.ops.attention import GeodesicAttention, GeodesicAttentionV2


def inject_transformer(
    model: nn.Module,
    manifold: RiemannianManifold,
    mode: str = "probe",
    layers: Optional[list] = None,
    attention_class: Optional[type] = None,
) -> nn.Module:
    """为 Transformer 模型注入 Λ-Flow 几何。

    Args:
        model: 目标 Transformer（GPT2LMHeadModel / BertModel / LlamaModel 等）。
        manifold: 已初始化的 RiemannianManifold。
        mode: "probe" | "attention" | "full"。
        layers: 要注入的层索引列表。None = 全部层。
        attention_class: 测地线注意力类（默认 GeodesicAttentionV2）。

    Returns:
        修改后的 model（原地修改）。
    """
    rule = InjectionRegistry.get("gpt2")  # 默认使用 GPT-2 规则作为通用模板
    if rule is None:
        raise RuntimeError("No transformer injection rule registered. Check injection/registry.py.")

    layer_pattern = rule.get("layer_pattern", "transformer.h.{i}")
    n_layers = rule.get("n_layers", getattr(model.config, "n_layer", 12))

    if layers is None:
        layers = list(range(n_layers))

    if mode == "probe":
        # 仅插入 metric predictor 作为探针，不修改注意力
        for idx in layers:
            layer_path = layer_pattern.format(i=idx)
            parts = layer_path.split(".")
            target = model
            for part in parts:
                target = getattr(target, part)
            # 在 target 层后插入 metric predictor hook
            # TODO: 实现 probe 模式下的前向 hook 注册
            pass
        return model

    elif mode == "attention":
        attn_cls = attention_class or GeodesicAttentionV2
        for idx in layers:
            layer_path = layer_pattern.format(i=idx)
            parts = layer_path.split(".")
            target = model
            for part in parts:
                target = getattr(target, part)
            # 替换 target.attn 为测地线注意力
            if hasattr(target, "attn"):
                dim = target.attn.c_attn.weight.shape[0]  # GPT-2 Conv1D
                n_heads = getattr(model.config, "n_head", 12)
                new_attn = attn_cls(
                    dim=dim,
                    num_heads=n_heads,
                    lambda_scale=manifold.lambda_scale,
                )
                # 复制权重（若维度兼容）
                try:
                    if hasattr(target.attn, "c_attn") and hasattr(new_attn, "c_attn"):
                        new_attn.c_attn.weight.data.copy_(target.attn.c_attn.weight.data)
                        if hasattr(target.attn.c_attn, "bias") and target.attn.c_attn.bias is not None:
                            new_attn.c_attn.bias.data.copy_(target.attn.c_attn.bias.data)
                    if hasattr(target.attn, "c_proj") and hasattr(new_attn, "c_proj"):
                        new_attn.c_proj.weight.data.copy_(target.attn.c_proj.weight.data)
                        if hasattr(target.attn.c_proj, "bias") and target.attn.c_proj.bias is not None:
                            new_attn.c_proj.bias.data.copy_(target.attn.c_proj.bias.data)
                except Exception:
                    pass
                target.attn = new_attn
            else:
                raise AttributeError(f"Layer {layer_path} has no 'attn' attribute for attention injection.")
        return model

    elif mode == "full":
        # TODO: 替换所有运算为测地线版本（Conv1D → GeodesicConv1D, LN → CovariantLayerNorm）
        raise NotImplementedError("Transformer 'full' injection mode is not yet implemented.")

    else:
        raise ValueError(f"Unknown injection mode: {mode}")
