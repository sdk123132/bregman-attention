"""Λ-Flow GeometricModel + enable_geometry() — 框架入口。

为任意 PyTorch 模型注入黎曼几何能力。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Any, Union
from dataclasses import dataclass, field
import warnings

from lambda_flow.core.manifold import RiemannianManifold
from lambda_flow.core.metric_tensor import MetricTensor
from lambda_flow.metric.heteroscedastic import DiagonalMetricPredictor


# ============================================================
# 几何报告
# ============================================================

@dataclass
class GeometryReport:
    """一次 forward 的完整几何诊断报告。"""

    layer_outputs: List[torch.Tensor] = field(default_factory=list)
    """各层隐藏状态 [B, S, D]（h_0, h_1, ..., h_L）"""

    g_diags: List[torch.Tensor] = field(default_factory=list)
    """各层对角度量 [B, S, D]"""

    scalar_curvatures: List[torch.Tensor] = field(default_factory=list)
    """各层标量曲率 [B, S]"""

    log_vars: List[torch.Tensor] = field(default_factory=list)
    """各层 log-variance [B, S, D]"""

    def curvature(self, layer: int) -> torch.Tensor:
        """返回第 layer 层的平均标量曲率（标量）。"""
        if layer < 0 or layer >= len(self.scalar_curvatures):
            raise IndexError(f"layer {layer} out of range [0, {len(self.scalar_curvatures)})")
        return self.scalar_curvatures[layer].mean().item()

    def uncertainty(self, token: int) -> float:
        """返回第 token 个位置的平均不确定性（跨层平均 g_diag 的均值）。"""
        vals = []
        for g in self.g_diags:
            if token < g.shape[1]:
                vals.append(g[:, token, :].mean().item())
        return sum(vals) / max(len(vals), 1)

    def uncertainty_topk(self, k: int = 10) -> List[Tuple[int, float]]:
        """返回最不确定的 k 个 token 位置及其分数。"""
        if not self.g_diags:
            return []
        avg_g = sum(g.mean(dim=-1) for g in self.g_diags) / len(self.g_diags)  # [B, S]
        vals = avg_g[0].tolist()  # batch 0
        indexed = [(i, v) for i, v in enumerate(vals)]
        indexed.sort(key=lambda x: -x[1])
        return indexed[:k]

    def dimension_importance(self) -> torch.Tensor:
        """返回每个维度的平均曲率贡献（溯源）。[D]"""
        importances = []
        for curves in self.scalar_curvatures:
            if curves.ndim >= 2:
                importances.append(curves.mean(dim=(0, 1)))
        if not importances:
            return torch.tensor([])
        return torch.stack(importances).mean(dim=0)

    def attention_head_curvature(self, num_heads: int = 12) -> List[float]:
        """返回每个注意力头的平均曲率（按维度均分）。"""
        dim_import = self.dimension_importance()
        if dim_import.numel() == 0:
            return []
        D = dim_import.numel()
        d_head = D // num_heads
        head_scores = []
        for h in range(num_heads):
            head_scores.append(dim_import[h * d_head:(h + 1) * d_head].mean().item())
        return head_scores

    def ood_score(self) -> float:
        """零样本 OOD 分数（g_diag 均值跨层平均，归一化）。"""
        if not self.g_diags:
            return 0.5
        vals = [g.mean().item() for g in self.g_diags]
        avg = sum(vals) / len(vals)
        # 简单归一化：g_diag ∈ [1.0, 1 + λ e³]
        return min(max((avg - 1.0) / 6.0, 0.0), 1.0)

    def layer_compress_ratio(self) -> float:
        """被压缩层比例（标量曲率 ≈ 0 的层数 / 总层数）。"""
        if not self.scalar_curvatures:
            return 0.0
        compressed = sum(1 for s in self.scalar_curvatures if s.abs().mean().item() < 1e-4)
        return compressed / len(self.scalar_curvatures)

    def to_dataframe(self) -> 'pd.DataFrame':
        """将几何报告转换为 pandas DataFrame，便于可视化与导出。"""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("to_dataframe requires pandas. Install: pip install pandas") from exc

        rows = []
        num_layers = len(self.g_diags)
        for layer_idx in range(num_layers):
            g = self.g_diags[layer_idx]
            c = self.scalar_curvatures[layer_idx] if layer_idx < len(self.scalar_curvatures) else None
            B, S, D = g.shape
            for b in range(min(B, 1)):  # 仅展示 batch 0
                for s in range(S):
                    row = {
                        "layer": layer_idx,
                        "batch": b,
                        "token_pos": s,
                        "g_diag_mean": g[b, s].mean().item(),
                        "g_diag_std": g[b, s].std().item(),
                        "g_diag_max": g[b, s].max().item(),
                        "scalar_curvature": c[b, s].mean().item() if c is not None else 0.0,
                    }
                    rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> Dict[str, Any]:
        """返回 JSON 可序列化的摘要。"""
        return {
            "num_layers": len(self.g_diags),
            "avg_curvature": sum(self.curvature(i) for i in range(len(self.scalar_curvatures))) / max(len(self.scalar_curvatures), 1),
            "avg_uncertainty": sum(self.uncertainty(i) for i in range(min(5, len(self.g_diags)))) / max(min(5, len(self.g_diags)), 1),
            "top_uncertain_tokens": [(i, round(v, 4)) for i, v in self.uncertainty_topk(5)],
            "compress_ratio": round(self.layer_compress_ratio(), 4),
            "dim_importance_top5": self.dimension_importance()[:5].tolist() if self.dimension_importance().numel() >= 5 else [],
        }


# ============================================================
# GeometricModel — 包装任意 nn.Module
# ============================================================

class GeometricModel(nn.Module):
    """几何增强模型包装器。

    在原始模型的每层之间插入度量预测器，收集几何信息。
    """

    def __init__(
        self,
        model: nn.Module,
        manifold: RiemannianManifold,
        injected_layers: List[int],
        mode: str = "probe",
    ):
        super().__init__()
        self.model = model
        self.manifold = manifold
        self.injected_layers = set(injected_layers)
        self.mode = mode
        self._last_geometry: Optional[GeometryReport] = None

    @property
    def last_geometry(self) -> Optional[GeometryReport]:
        return self._last_geometry

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_geometry: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, GeometryReport]]:
        """前向传播。

        当 return_geometry=True 时，返回 (output, GeometryReport)。
        λ=0 时，输出与原始模型完全一致。
        """
        if not return_geometry:
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs,
            )

        # 带几何收集的 forward
        if self.manifold.lambda_scale == 0.0:
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=True,
                **kwargs,
            )
            hidden_states = output.get("hidden_states", [])
            # λ=0: 全 1 度量
            report = GeometryReport(
                layer_outputs=list(hidden_states),
                g_diags=[torch.ones_like(h) for h in hidden_states[1:]],  # skip embedding
                scalar_curvatures=[torch.zeros_like(h[:, :, 0]) for h in hidden_states[1:]],
                log_vars=[-5.0 * torch.ones_like(h) for h in hidden_states[1:]],
            )
            self._last_geometry = report
            return output, report

        # λ > 0: 逐层收集几何
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            **kwargs,
        )
        hidden_states = output.get("hidden_states", [])

        # 为每层计算度量
        g_diags = []
        curvatures = []
        log_vars = []
        for i, h in enumerate(hidden_states):
            if i == 0:
                continue  # skip embedding layer
            if h is None:
                continue

            if self.manifold.lambda_scale > 0 and self.manifold.metric_fn is not None:
                g_d, mu, lv, ss = self.manifold.metric_fn(h)
                g_diags.append(g_d)
                log_vars.append(lv)
            else:
                g_diags.append(torch.ones_like(h))
                log_vars.append(-5.0 * torch.ones_like(h))

            # 曲率
            try:
                curv = self.manifold.scalar_curvature(h.unsqueeze(0) if h.ndim == 2 else h)
                curvatures.append(curv)
            except Exception:
                curvatures.append(torch.zeros_like(h[:, :, 0] if h.ndim == 3 else h[:, 0]))

        report = GeometryReport(
            layer_outputs=[h for h in hidden_states if h is not None],
            g_diags=g_diags,
            scalar_curvatures=curvatures,
            log_vars=log_vars,
        )
        self._last_geometry = report
        return output, report


# ============================================================
# enable_geometry() — 一行注入
# ============================================================

def enable_geometry(
    model: nn.Module,
    lambda_scale: float = 0.01,
    layers: Optional[List[int]] = None,
    metric_predictor: Optional[nn.Module] = None,
    mode: str = "probe",
    predictor_hidden_dim: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> GeometricModel:
    """为任意 PyTorch 模型注入 Λ-Flow 几何能力。

    这是框架的唯一入口。用户只需一行代码：
        geo_model = enable_geometry(model, lambda_scale=0.01)

    Args:
        model: 任意 PyTorch nn.Module（推荐 HuggingFace 模型）
        lambda_scale: 度量耦合强度。0 = 等价于原始模型
        layers: 要注入的层索引（None = 自动检测所有 Transformer/隐藏层）
        metric_predictor: 预训练的度量预测器（None = 新建）
        mode: 注入模式
            "probe" — 仅在层间收集几何，不修改模型运算
            "attention" — 替换 attention 为测地线注意力（需架构适配）
            "full" — 替换所有距离运算（需架构适配）
        predictor_hidden_dim: 度量预测器的隐藏维度
        device: 目标设备

    Returns:
        GeometricModel — 支持 return_geometry=True

    Example:
        >>> model = GPT2LMHeadModel.from_pretrained("gpt2")
        >>> geo_model = enable_geometry(model, lambda_scale=0.01)
        >>> output, geom = geo_model(x, return_geometry=True)
        >>> print(geom.curvature(layer=3))
    """
    # 检测模型维度
    dim = _detect_model_dim(model)
    if dim is None:
        raise ValueError("Cannot detect model hidden dimension. "
                         "Please pass metric_predictor with explicit dim.")

    # 自动检测层索引
    if layers is None:
        layers = _detect_layers(model)

    # 创建流形
    manifold = RiemannianManifold(
        dim=dim,
        lambda_scale=lambda_scale,
        metric_predictor=metric_predictor,
        predictor_hidden_dim=predictor_hidden_dim,
        device=device,
    )
    if device is not None:
        manifold.metric_fn.to(device)

    # 注入
    if mode in ("attention", "full"):
        injected = _inject_geodesic_attention(model, layers, manifold)
        if mode == "full":
            _inject_geodesic_layernorm(injected, layers)
        return GeometricModel(injected, manifold, layers, mode)
    else:
        return GeometricModel(model, manifold, layers, "probe")


# ============================================================
# 辅助函数
# ============================================================

def _detect_model_dim(model: nn.Module) -> Optional[int]:
    """检测模型的隐藏维度。"""
    # 常见属性名
    for attr in ["config.n_embd", "config.hidden_size", "config.d_model",
                 "hidden_size", "d_model", "n_embd"]:
        val = model
        for part in attr.split("."):
            val = getattr(val, part, None)
            if val is None:
                break
        if isinstance(val, int) and val > 0:
            return val
    return None


def _detect_layers(model: nn.Module) -> List[int]:
    """自动检测 Transformer 层索引。"""
    layers = []
    # GPT-2 / BERT / LLaMA 风格
    for name, module in model.named_modules():
        if "h." in name or "layer." in name or "layers." in name:
            try:
                idx = int(name.split(".")[1])
                if idx not in layers:
                    layers.append(idx)
            except (IndexError, ValueError):
                pass
    if not layers:
        # 默认：返回所有子模块的索引
        return list(range(12))  # 假设 12 层
    return sorted(layers)


def _inject_geodesic_attention(
    model: nn.Module,
    layers: List[int],
    manifold: RiemannianManifold,
) -> nn.Module:
    """将指定层的注意力替换为测地线注意力（GPT-2 风格）。

    注：这需要模型暴露 attention 子模块。对 HuggingFace GPT2 已验证。
    """
    try:
        from lambda_flow.attention.geodesic_attention import (
            GeodesicAttention,
            copy_gpt2_attention_weights,
        )
    except ImportError:
        warnings.warn("GeodesicAttention not available; mode='probe' used.")
        return model

    for layer_idx in layers:
        # GPT-2: transformer.h.{idx}.attn
        for attr_path in [
            f"transformer.h.{layer_idx}.attn",
            f"transformer.h.{layer_idx}.self_attention",
            f"encoder.layer.{layer_idx}.attention.self",
        ]:
            parent = model
            parts = attr_path.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p, None)
                if parent is None:
                    break
            if parent is None:
                continue
            orig_attn = getattr(parent, parts[-1], None)
            if orig_attn is not None:
                try:
                    # 提取维度信息
                    if hasattr(orig_attn, "c_attn"):
                        dim = orig_attn.c_attn.nx
                        n_heads = orig_attn.num_heads
                    else:
                        continue

                    geo_attn = GeodesicAttention(dim, n_heads, manifold.lambda_scale)
                    copy_gpt2_attention_weights(geo_attn, orig_attn)
                    setattr(parent, parts[-1], geo_attn)
                except Exception as e:
                    warnings.warn(f"Failed to inject geodesic attention at {attr_path}: {e}")

    return model


def _inject_geodesic_layernorm(
    model: nn.Module,
    layers: List[int],
) -> nn.Module:
    """mode='full' 附加注入 — 将 LayerNorm 替换为 GeodesicLayerNorm。

    对 GPT-2/BERT/LLaMA 的每个指定层，找到其 LayerNorm 子模块并替换。
    """
    try:
        from lambda_flow.ops.normalization import GeodesicLayerNorm
    except ImportError:
        warnings.warn("GeodesicLayerNorm not available; skipping layernorm injection.")
        return model

    for layer_idx in layers:
        for ln_path in [
            f"transformer.h.{layer_idx}.ln_1",
            f"transformer.h.{layer_idx}.ln_2",
            f"encoder.layer.{layer_idx}.attention.output.LayerNorm",
            f"encoder.layer.{layer_idx}.output.LayerNorm",
            f"model.layers.{layer_idx}.input_layernorm",
            f"model.layers.{layer_idx}.post_attention_layernorm",
        ]:
            parent = model
            parts = ln_path.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p, None)
                if parent is None:
                    break
            if parent is None:
                continue
            orig_ln = getattr(parent, parts[-1], None)
            if isinstance(orig_ln, nn.LayerNorm):
                geo_ln = GeodesicLayerNorm(orig_ln.normalized_shape[0], eps=orig_ln.eps)
                # 复制标准化后权重
                with torch.no_grad():
                    if hasattr(orig_ln, 'weight') and orig_ln.weight is not None:
                        geo_ln.ln.weight.copy_(orig_ln.weight)
                    if hasattr(orig_ln, 'bias') and orig_ln.bias is not None:
                        geo_ln.ln.bias.copy_(orig_ln.bias)
                setattr(parent, parts[-1], geo_ln)

    return model
