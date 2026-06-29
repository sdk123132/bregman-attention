"""LambdaFlow 核心配置模块。"""
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, TYPE_CHECKING
import json
from pathlib import Path

if TYPE_CHECKING:
    from transformers import GPT2Config as _GPT2Config


@dataclass
class SparseConfig:
    """Λ-Flow 稀疏策略配置。

    三种策略：
    - ``dense``: 原始密集注意力（基线）。
    - ``low_rank``: 低秩度量近似，存储/传输从 ``O(S·D)`` 降到 ``O(S·K + D·K)``。
    - ``metric_guided``: 度量引导的局部连通性稀疏，计算从 ``O(S²·D)`` 降到 ``O(S·k·D)``。
    """
    strategy: str = "dense"  # 'dense', 'low_rank', 'metric_guided'
    rank: int = 16           # 低秩近似的 K
    neighbor_threshold: float = 0.9  # 分数百分位阈值（0.9 = 保留 top 10%）
    max_neighbors: int = 64  # 单个 query 的最大邻居数


@dataclass
class LambdaFlowConfig:
    """Λ-Flow 全局配置。

    参数默认值与 MVP 中的硬编码参数保持一致，确保从单文件迁移时
    无需修改即可复现原有实验。
    """
    # GPT-2 架构参数
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_inner: int = 3072
    activation_function: str = "gelu_new"
    resid_pdrop: float = 0.1
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02

    # Λ-Flow 特有参数
    lambda_scale: float = 0.01
    use_cgl: bool = False
    shared_weights: bool = False
    sparsity_factor: Optional[float] = None

    # 稀疏策略配置
    sparse_config: SparseConfig = field(default_factory=SparseConfig)

    # 训练参数
    num_steps: int = 5000
    batch_size: int = 2
    lr: float = 5e-5
    weight_decay: float = 0.01
    use_fp16: bool = True
    max_grad_norm: float = 1.0
    eval_interval: int = 500
    patience: int = 3
    max_length: int = 256

    # 数据/设备
    device: str = "cuda"
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    tokenizer_name: str = "gpt2"

    # 检查点
    checkpoint_dir: str = "."
    checkpoint_name_template: str = "lambda_{lambda_scale}_checkpoint.pt"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LambdaFlowConfig":
        """从字典加载配置，忽略未知字段。"""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str) -> "LambdaFlowConfig":
        """从 JSON 文件加载配置。"""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_yaml(cls, path: str) -> "LambdaFlowConfig":
        """从 YAML 文件加载配置。"""
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_dict(yaml.safe_load(f))
        except ImportError as exc:
            raise ImportError("PyYAML is required for YAML config loading. Install with: pip install pyyaml") from exc

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典。"""
        return asdict(self)

    def to_json(self, path: str, indent: int = 2) -> None:
        """保存为 JSON 文件。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent, ensure_ascii=False)

    def to_gpt2_config(self) -> "GPT2Config":
        """转换为 ``transformers.GPT2Config`` 对象。"""
        from transformers import GPT2Config
        return GPT2Config(
            vocab_size=self.vocab_size,
            n_positions=self.n_positions,
            n_embd=self.n_embd,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_inner=self.n_inner,
            activation_function=self.activation_function,
            resid_pdrop=self.resid_pdrop,
            embd_pdrop=self.embd_pdrop,
            attn_pdrop=self.attn_pdrop,
            layer_norm_epsilon=self.layer_norm_epsilon,
            initializer_range=self.initializer_range,
        )

    def get_checkpoint_path(self, lambda_scale: Optional[float] = None) -> str:
        """根据当前 lambda_scale 生成检查点路径。"""
        ls = lambda_scale if lambda_scale is not None else self.lambda_scale
        return str(Path(self.checkpoint_dir) / self.checkpoint_name_template.format(lambda_scale=ls))

