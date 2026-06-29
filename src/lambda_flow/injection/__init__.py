"""Λ-Flow 架构注入层。"""
from lambda_flow.injection.registry import InjectionRegistry
from lambda_flow.injection.executor import (
    inject_cnn,
    inject_rnn,
    inject_mamba,
    inject_gnn,
    auto_inject,
)
from lambda_flow.injection.transformer import inject_transformer

__all__ = [
    "InjectionRegistry",
    "inject_transformer",
    "inject_cnn",
    "inject_rnn",
    "inject_mamba",
    "inject_gnn",
    "auto_inject",
]
