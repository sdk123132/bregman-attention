"""Λ-Flow 几何诊断：不确定性溯源。

将 g_diag 从标量 OOD 分数扩展为 token/dim/head 级溯源。
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np


def trace_uncertainty(
    g_diags: List[torch.Tensor],
    log_vars: List[torch.Tensor],
    tokens: Optional[List[str]] = None,
) -> Dict:
    """不确定性完整溯源。

    Args:
        g_diags: List of [B, S, D] — 各层对角度量
        log_vars: List of [B, S, D] — 各层 log-variance
        tokens: 可选 token 字符串列表

    Returns:
        详细诊断报告 dict
    """
    if not g_diags:
        return {"error": "no g_diags provided"}

    L = len(g_diags)
    B, S, D = g_diags[0].shape

    # 1. 逐 token 不确定性
    token_uncertainty = torch.zeros(L, S)
    for l in range(L):
        token_uncertainty[l] = g_diags[l][0, :, :].mean(dim=-1)  # [S]

    avg_token_uncertainty = token_uncertainty.mean(dim=0)  # [S]

    # 2. 逐维度平均曲率
    dim_curvature = torch.zeros(D)
    for l in range(L):
        sigma_sq = g_diags[l] - 1.0
        dim_curvature += sigma_sq[0].mean(dim=0)  # [D]
    dim_curvature /= max(L, 1)

    # 3. 逐层统计
    layer_stats = []
    for l in range(L):
        g = g_diags[l]
        lv = log_vars[l]
        layer_stats.append({
            "layer": l,
            "g_mean": g.mean().item(),
            "g_std": g.std().item(),
            "g_max": g.max().item(),
            "logvar_mean": lv.mean().item(),
            "logvar_std": lv.std().item(),
        })

    # 4. 方向翻转检测
    from lambda_flow.diagnostics.compression import detect_inverted_layers
    inverted_info = detect_inverted_layers(g_diags, log_vars)

    # 5. Token-level 溯源
    top_tokens = []
    sorted_idx = avg_token_uncertainty.argsort(descending=True)
    for i in sorted_idx[:10]:
        item = {
            "position": int(i),
            "score": round(avg_token_uncertainty[i].item(), 4),
        }
        if tokens and int(i) < len(tokens):
            item["token"] = tokens[int(i)]
        top_tokens.append(item)

    # 6. 维度级溯源
    top_dims = []
    sorted_dim = dim_curvature.argsort(descending=True)
    for i in sorted_dim[:10]:
        top_dims.append({
            "dimension": int(i),
            "importance": round(dim_curvature[i].item(), 6),
        })

    return {
        "num_layers": L,
        "num_tokens": S,
        "hidden_dim": D,
        "token_uncertainty": top_tokens,
        "dimension_importance": top_dims,
        "layer_stats": layer_stats,
        "inverted_info": inverted_info,
        "global_uncertainty": round(avg_token_uncertainty.mean().item(), 4),
        "global_uncertainty_std": round(avg_token_uncertainty.std().item(), 4),
    }


def ood_score_from_g_diag(
    g_diags: List[torch.Tensor],
    aggregation: str = "mean_max",
    no_flip: bool = True,
) -> Dict[str, float]:
    """从 g_diag 列表计算 OOD 分数。

    Args:
        g_diags: 各层对角度量
        aggregation: "mean" | "max" | "mean_max" (层内 mean，跨层 max)
        no_flip: 是否忽略方向翻转层

    Returns:
        {layer_l: score, ...} + {"best_layer": l, "best_score": s}
    """
    if not g_diags:
        return {}

    L = len(g_diags)
    scores = {}

    for l in range(L):
        g = g_diags[l]
        if aggregation == "mean":
            s = g.mean().item()
        elif aggregation == "max":
            s = g.max().item()
        elif aggregation == "mean_max":
            s = g.mean(dim=-1).max().item()
        else:
            s = g.mean().item()

        scores[f"layer_{l}"] = round(s, 4)

    best_layer = max(
        range(L),
        key=lambda l: scores[f"layer_{l}"] if scores[f"layer_{l}"] >= 0.5 else 0
    )

    return {
        **scores,
        "best_layer": best_layer,
        "best_score": scores[f"layer_{best_layer}"],
    }
