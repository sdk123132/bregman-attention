"""LambdaFlow 检查点管理工具。"""
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn


class CheckpointManager:
    """支持版本化保存/加载的检查点管理器。

    检查点格式::

        {
            "state_dict": { ... },
            "metadata": {
                "lambda_scale": 0.1,
                "version": "1.0.0",
                "config": { ... },
                ...
            }
        }

    对于旧版纯 ``state_dict`` 检查点（如 ``lambda_*.pt``），
    加载时自动兼容并尝试从模型属性推断 ``lambda_scale``。
    """

    VERSION = "1.0.0"

    def __init__(self, checkpoint_dir: str = "."):
        self.checkpoint_dir = Path(checkpoint_dir)

    def _infer_metadata(self, model: nn.Module) -> Dict[str, Any]:
        """从模型对象推断元数据。"""
        meta: Dict[str, Any] = {}
        if hasattr(model, "lambda_scale"):
            meta["lambda_scale"] = getattr(model, "lambda_scale")
        if hasattr(model, "config"):
            try:
                meta["config"] = model.config.to_dict()
            except AttributeError:
                pass
        return meta

    def save_checkpoint(
        self,
        model: nn.Module,
        path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """保存带元数据的检查点。

        Args:
            model: 要保存的模型。
            path: 保存路径（相对于 ``checkpoint_dir`` 或绝对路径）。
            metadata: 额外元数据，会与自动推断的元数据合并。

        Returns:
            最终保存的绝对路径。
        """
        save_path = self.checkpoint_dir / path if not Path(path).is_absolute() else Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        auto_meta = self._infer_metadata(model)
        merged_meta = {
            **auto_meta,
            "version": self.VERSION,
        }
        if metadata:
            merged_meta.update(metadata)

        payload = {
            "state_dict": model.state_dict(),
            "metadata": merged_meta,
        }
        torch.save(payload, save_path)
        return str(save_path)

    def load_checkpoint(
        self,
        model: nn.Module,
        path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """加载检查点，兼容旧版纯 ``state_dict`` 格式。

        Args:
            model: 目标模型。
            path: 检查点路径。
            device: 加载目标设备。
            strict: 是否严格匹配 ``state_dict`` 键。

        Returns:
            提取的元数据字典（可能为空）。
        """
        load_path = self.checkpoint_dir / path if not Path(path).is_absolute() else Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {load_path}")

        map_location = device or "cpu"
        payload = torch.load(load_path, map_location=map_location)

        if isinstance(payload, dict) and "state_dict" in payload:
            state_dict = payload["state_dict"]
            metadata = payload.get("metadata", {})
        else:
            # 旧版兼容：payload 本身就是 state_dict
            state_dict = payload
            metadata = {}

        model.load_state_dict(state_dict, strict=strict)
        return metadata

    def list_checkpoints(self, pattern: str = "lambda_*_checkpoint.pt") -> list:
        """列出匹配模式的检查点文件。"""
        return sorted(self.checkpoint_dir.glob(pattern))
