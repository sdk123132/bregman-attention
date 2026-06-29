"""Λ-Flow 架构注入规则注册表。

每种架构定义其"哪些层需要度量"的规则。
"""

from typing import Dict, List, Callable, Optional, Any
import torch.nn as nn


# 注入规则类型
InjectionRule = Callable[[nn.Module], Dict[str, Any]]


class InjectionRegistry:
    """架构注入规则注册表。"""

    _rules: Dict[str, InjectionRule] = {}

    @classmethod
    def register(cls, name: str):
        """装饰器：注册注入规则。"""
        def decorator(func: InjectionRule):
            cls._rules[name] = func
            return func
        return decorator

    @classmethod
    def get(cls, name: str) -> Optional[InjectionRule]:
        return cls._rules.get(name)

    @classmethod
    def detect_architecture(cls, model: nn.Module) -> Optional[str]:
        """自动检测模型架构类型。"""
        model_name = type(model).__name__.lower()
        model_str = str(model).lower()

        if "gpt2" in model_name or "gpt2" in model_str:
            return "gpt2"
        if "bert" in model_name or "bert" in model_str:
            return "bert"
        if "llama" in model_name or "llama" in model_str:
            return "llama"
        if "vit" in model_name or "vision" in model_name:
            return "vit"
        if "mamba" in model_name or "ssm" in model_name:
            return "mamba"
        if "resnet" in model_name or "conv" in model_name:
            return "cnn"
        if "lstm" in model_name or "gru" in model_name or "rnn" in model_name:
            return "rnn"

        return None

    @classmethod
    def list_architectures(cls) -> List[str]:
        return list(cls._rules.keys())


# ============================================================
# 预定义规则
# ============================================================

@InjectionRegistry.register("gpt2")
def gpt2_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """GPT-2 注入规则：每层 transformer.h.{i} 之间。"""
    n_layer = getattr(model.config, "n_layer", 12)
    hidden_dim = getattr(model.config, "n_embd", 768)
    return {
        "architecture": "gpt2",
        "n_layers": n_layer,
        "hidden_dim": hidden_dim,
        "layer_pattern": "transformer.h.{i}",
        "inject_after": list(range(n_layer)),  # 每层后注入
        "attention_class": "Conv1D",  # GPT-2 特有
    }


@InjectionRegistry.register("bert")
def bert_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """BERT 注入规则。"""
    n_layer = getattr(model.config, "num_hidden_layers", 12)
    hidden_dim = getattr(model.config, "hidden_size", 768)
    return {
        "architecture": "bert",
        "n_layers": n_layer,
        "hidden_dim": hidden_dim,
        "layer_pattern": "encoder.layer.{i}",
        "inject_after": list(range(n_layer)),
        "attention_class": "BertSelfAttention",
    }


@InjectionRegistry.register("llama")
def llama_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """LLaMA 注入规则（probe-only，不替换 attention）。"""
    n_layer = getattr(model.config, "num_hidden_layers", 32)
    hidden_dim = getattr(model.config, "hidden_size", 4096)
    return {
        "architecture": "llama",
        "n_layers": n_layer,
        "hidden_dim": hidden_dim,
        "layer_pattern": "model.layers.{i}",
        "inject_after": list(range(n_layer)),
        "mode_hint": "probe",  # LLaMA attention 不适合直接替换
    }


@InjectionRegistry.register("vit")
def vit_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """ViT 注入规则。"""
    n_layer = getattr(model.config, "num_hidden_layers", 12)
    hidden_dim = getattr(model.config, "hidden_size", 768)
    return {
        "architecture": "vit",
        "n_layers": n_layer,
        "hidden_dim": hidden_dim,
        "layer_pattern": "encoder.layer.{i}",
        "inject_after": list(range(n_layer)),
        "mode_hint": "probe",
    }


@InjectionRegistry.register("cnn")
def cnn_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """通用 CNN 注入规则（ResNet 风格）。"""
    # CNN 无固定层数，需遍历
    hidden_dim = 512  # default guess
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hidden_dim = module.out_channels
            break

    return {
        "architecture": "cnn",
        "hidden_dim": hidden_dim,
        "layer_pattern": "layer{i}",
        "inject_after": [],  # 手动指定
        "mode_hint": "probe",
        "note": "CNN 注入需在池化/展平前插入 MetricPredictor",
    }


@InjectionRegistry.register("rnn")
def rnn_injection_rule(model: nn.Module) -> Dict[str, Any]:
    """RNN/LSTM/GRU 注入规则。"""
    hidden_dim = None
    for name, module in model.named_modules():
        if isinstance(module, (nn.LSTM, nn.GRU, nn.RNN)):
            hidden_dim = module.hidden_size
            break

    return {
        "architecture": "rnn",
        "hidden_dim": hidden_dim or 256,
        "layer_pattern": "rnn",
        "inject_after": [],
        "mode_hint": "probe",
        "note": "RNN 注入需在每步隐状态更新后收集度量",
    }
