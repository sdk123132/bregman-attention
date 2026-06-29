"""Λ-Flow 预训练几何先验模块。

蓝图定位：
    - 在通用语料上预训练一个"几何先验"（通用度量预测器），
      类似于 ImageNet 在视觉领域的预训练作用。
    - 新模型注入时，只需 100 步微调即可适配特定架构。

使用方式（蓝图 II.5）：
    >>> geo_prior = torch.hub.load("lambdaflow/geometry", "gpt2_prior")
    >>> geo_model = enable_geometry(
    ...     my_model,
    ...     metric_predictor=geo_prior,
    ...     finetune_steps=100
    ... )
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
from pathlib import Path

from lambda_flow.metric.heteroscedastic import HeteroscedasticPredictor, DiagonalMetricPredictor
from lambda_flow.metric.low_rank import LowRankHeteroscedasticPredictor


class GeometricPrior(nn.Module):
    """预训练几何先验：封装已训练好的度量预测器 + 适配器。

    支持两种使用模式：
        1. 直接加载：维度匹配时直接使用。
        2. 适配微调：维度不匹配时通过线性适配器投影。
    """

    def __init__(
        self,
        base_predictor: nn.Module,
        source_dim: int,
        target_dim: Optional[int] = None,
    ):
        super().__init__()
        self.base_predictor = base_predictor
        self.source_dim = source_dim
        self.target_dim = target_dim or source_dim

        # 维度适配器（若源维度 ≠ 目标维度）
        if self.target_dim != self.source_dim:
            self.adapter = nn.Linear(self.source_dim, self.target_dim, bias=False)
        else:
            self.adapter = None

    def forward(self, h: torch.Tensor) -> tuple:
        """
        Args:
            h: ``[B, S, D_target]`` 目标模型隐状态。

        Returns:
            与 base_predictor 相同的输出格式，维度已适配。
        """
        if self.adapter is not None:
            h = self.adapter(h)
        return self.base_predictor(h)

    def save(self, path: str):
        """保存先验检查点。"""
        torch.save({
            "state_dict": self.state_dict(),
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "predictor_type": type(self.base_predictor).__name__,
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "GeometricPrior":
        """加载先验检查点。"""
        ckpt = torch.load(path, map_location=device)
        predictor_type = ckpt.get("predictor_type", "DiagonalMetricPredictor")
        source_dim = ckpt["source_dim"]
        target_dim = ckpt["target_dim"]

        # 根据类型重建基础预测器
        if predictor_type == "LowRankHeteroscedasticPredictor":
            base = LowRankHeteroscedasticPredictor(source_dim)
        elif predictor_type == "HeteroscedasticPredictor":
            base = HeteroscedasticPredictor(source_dim)
        else:
            base = DiagonalMetricPredictor(source_dim)

        prior = cls(base, source_dim, target_dim)
        prior.load_state_dict(ckpt["state_dict"])
        return prior


def load_pretrained_prior(
    name: str = "gpt2",
    device: str = "cpu",
    cache_dir: Optional[str] = None,
) -> GeometricPrior:
    """从 HuggingFace Hub 或本地缓存加载预训练几何先验。

    Args:
        name: 先验名称（如 "gpt2", "bert-base", "llama-7b"）。
        device: 加载设备。
        cache_dir: 本地缓存目录。

    Returns:
        GeometricPrior 实例。

    Raises:
        FileNotFoundError: 若先验不存在且无法下载。
    """
    # TODO: 接入 torch.hub 或 HuggingFace Hub 下载逻辑
    # 当前为接口桩，优先从本地缓存加载
    if cache_dir is not None:
        local_path = Path(cache_dir) / f"{name}_geometric_prior.pt"
        if local_path.exists():
            return GeometricPrior.load(str(local_path), device=device)
    raise FileNotFoundError(
        f"Pretrained geometric prior '{name}' not found. "
        "Please train one locally or download from the model hub."
    )
