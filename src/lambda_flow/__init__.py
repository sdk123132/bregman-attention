"""Λ-Flow: 黎曼计算框架。

为任意 PyTorch 模型注入可学习的黎曼几何。
使用方式：
    from lambdaflow import enable_geometry
    geo_model = enable_geometry(model, lambda_scale=0.01)
    output, geom = geo_model(x, return_geometry=True)
"""

__version__ = "2.0.0"

# ============================================================
# 框架入口 — enable_geometry()
# ============================================================
from lambda_flow.core.geometric_model import (
    enable_geometry,
    GeometricModel,
    GeometryReport,
)

# ============================================================
# 核心运行时
# ============================================================
from lambda_flow.core.manifold import RiemannianManifold, make_euclidean
from lambda_flow.core.metric_tensor import MetricTensor
from lambda_flow.core.config import LambdaFlowConfig
from lambda_flow.core.base import LambdaModel, LambdaBlock

# ============================================================
# 度量预测器
# ============================================================
from lambda_flow.metric.heteroscedastic import (
    HeteroscedasticPredictor,
    DiagonalMetricPredictor,
)
from lambda_flow.metric.pretrained import GeometricPrior, load_pretrained_prior
from lambda_flow.metric.factory import MetricPredictorFactory

# ============================================================
# 测地线运算
# ============================================================
from lambda_flow.attention.geodesic_attention import GeodesicAttention

# ============================================================
# 几何运算库
# ============================================================
from lambda_flow.geometry import (
    christoffel_diagonal,
    christoffel_bound,
    sectional_curvature_diagonal,
    ricci_curvature_diagonal,
    scalar_curvature_diagonal,
    curvature_report,
    geodesic_distance_diagonal,
    pairwise_geodesic_matrix,
    exp_map_diagonal,
    log_map_diagonal,
    parallel_transport_diagonal,
    levi_civita_transport,
    levi_civita_transport_simple,
    smooth_metric_predictor,
    RicciFlowEvolver,
)

# ============================================================
# 诊断
# ============================================================
from lambda_flow.diagnostics import (
    trace_uncertainty,
    ood_score_from_g_diag,
    detect_inverted_layers,
    compression_analysis,
)

# ============================================================
# 注入规则
# ============================================================
from lambda_flow.injection import (
    InjectionRegistry,
    inject_transformer,
    inject_cnn,
    inject_rnn,
    inject_mamba,
    inject_gnn,
)

# ============================================================
# 模型 (保留兼容性)
# ============================================================
from lambda_flow.models.lambda_transformer import LambdaTransformer, LambdaTransformerBlock

# ============================================================
# OOD 检测 (保留兼容性)
# ============================================================
from lambda_flow.ood.detector import OODDetector

# ============================================================
# 训练 & 工具
# ============================================================
from lambda_flow.utils.checkpoint import CheckpointManager
from lambda_flow.training.trainer import train_mvp, run_experiment_protocol, run_sanity_check
from lambda_flow.training.evaluators import (
    evaluate_perplexity,
    evaluate_perplexity_by_frequency,
    evaluate_baseline_gpt2,
)
from lambda_flow.training.geo_trainer import GeometricTrainer, GeometricTrainConfig

__all__ = [
    "__version__",
    # 框架入口
    "enable_geometry",
    "GeometricModel",
    "GeometryReport",
    # 核心
    "RiemannianManifold",
    "make_euclidean",
    "MetricTensor",
    "LambdaFlowConfig",
    "LambdaModel",
    "LambdaBlock",
    # 度量
    "HeteroscedasticPredictor",
    "DiagonalMetricPredictor",
    "GeometricPrior",
    "load_pretrained_prior",
    "MetricPredictorFactory",
    # 测地线运算
    "GeodesicAttention",
    # 几何库
    "christoffel_diagonal",
    "christoffel_bound",
    "sectional_curvature_diagonal",
    "ricci_curvature_diagonal",
    "scalar_curvature_diagonal",
    "curvature_report",
    "geodesic_distance_diagonal",
    "pairwise_geodesic_matrix",
    "exp_map_diagonal",
    "log_map_diagonal",
    "parallel_transport_diagonal",
    "levi_civita_transport",
    "levi_civita_transport_simple",
    "smooth_metric_predictor",
    "RicciFlowEvolver",
    # 诊断
    "trace_uncertainty",
    "ood_score_from_g_diag",
    "detect_inverted_layers",
    "compression_analysis",
    # 注入
    "InjectionRegistry",
    "inject_transformer",
    "inject_cnn",
    "inject_rnn",
    "inject_mamba",
    "inject_gnn",
    # 模型
    "LambdaTransformer",
    "LambdaTransformerBlock",
    # OOD
    "OODDetector",
    # 训练
    "CheckpointManager",
    "train_mvp",
    "run_experiment_protocol",
    "run_sanity_check",
    "evaluate_perplexity",
    "evaluate_perplexity_by_frequency",
    "evaluate_baseline_gpt2",
    "GeometricTrainer",
    "GeometricTrainConfig",
]
