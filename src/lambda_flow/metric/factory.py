"""Λ-Flow 度量预测器工厂模块。

蓝图定位：
    - MetricPredictorFactory: 根据目标架构和维度自动选择最合适的度量预测器。
    - 支持对角、低秩、全度量三种模式，自动决策是否使用低秩近似。

使用方式：
    >>> factory = MetricPredictorFactory()
    >>> predictor = factory.create("gpt2", hidden_dim=768, lambda_scale=0.01)
"""

import torch.nn as nn
from typing import Optional, Literal

from lambda_flow.metric.heteroscedastic import HeteroscedasticPredictor, DiagonalMetricPredictor
from lambda_flow.metric.low_rank import LowRankHeteroscedasticPredictor


class MetricPredictorFactory:
    """度量预测器工厂：根据架构、维度、预算自动选择预测器类型。

    决策规则：
        - dim <= 512: 使用全对角预测器（DiagonMetricPredictor）。
        - 512 < dim <= 4096: 使用低秩预测器（LowRankHeteroscedasticPredictor），
          rank = max(16, dim // 48)。
        - dim > 4096: 使用低秩预测器，rank = max(64, dim // 64)，
          或考虑分块对角近似。
    """

    @staticmethod
    def create(
        architecture: str,
        hidden_dim: int,
        lambda_scale: float = 0.01,
        mode: Literal["auto", "diagonal", "low_rank", "full"] = "auto",
        rank: Optional[int] = None,
        hidden_dim_predictor: Optional[int] = None,
    ) -> nn.Module:
        """创建度量预测器。

        Args:
            architecture: 目标架构名称（如 "gpt2", "bert", "llama", "vit"）。
            hidden_dim: 隐藏维度 D。
            lambda_scale: Λ-Flow 耦合系数 λ。
            mode: "auto" 时自动选择；其他为强制模式。
            rank: 低秩模式下的秩 K（auto 时自动推断）。
            hidden_dim_predictor: 预测器 backbone 的 hidden 维度。

        Returns:
            nn.Module: 已初始化的度量预测器。
        """
        if mode == "auto":
            if hidden_dim <= 512:
                mode = "diagonal"
            else:
                mode = "low_rank"

        if mode == "diagonal":
            return DiagonalMetricPredictor(
                dim=hidden_dim,
                hidden_dim=hidden_dim_predictor,
                lambda_scale=lambda_scale,
            )
        elif mode == "low_rank":
            if rank is None:
                rank = max(16, hidden_dim // 48)
            return LowRankHeteroscedasticPredictor(
                dim=hidden_dim,
                rank=rank,
                hidden_dim=hidden_dim_predictor,
            )
        elif mode == "full":
            # 全度量张量 [B, S, D, D] — 当前未实现，回退到低秩
            # TODO: 实现 FullMetricPredictor（输出 4D 度量张量）
            return LowRankHeteroscedasticPredictor(
                dim=hidden_dim,
                rank=max(64, hidden_dim // 32),
                hidden_dim=hidden_dim_predictor,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def recommend_config(architecture: str, hidden_dim: int) -> dict:
        """返回推荐的预测器配置（供用户参考）。"""
        return {
            "architecture": architecture,
            "hidden_dim": hidden_dim,
            "recommended_mode": "diagonal" if hidden_dim <= 512 else "low_rank",
            "recommended_rank": max(16, hidden_dim // 48) if hidden_dim > 512 else None,
            "note": "Low-rank recommended for large dims to reduce FLOPs and memory.",
        }
