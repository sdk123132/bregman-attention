"""Λ-Flow 几何诊断：LayerNorm 不确定性压缩检测。

检测哪些层出现了 uncertainty compression（方向翻转/信号衰减）。
"""

import torch
from typing import List, Dict, Tuple, Optional


def detect_inverted_layers(
    g_diags: List[torch.Tensor],
    log_vars: List[torch.Tensor],
    id_g_diags: Optional[List[torch.Tensor]] = None,
    id_log_vars: Optional[List[torch.Tensor]] = None,
) -> Dict:
    """检测压缩层和方向翻转层。

    Args:
        g_diags: OOD 样本的各层 g_diag（或单一样本集）
        log_vars: 对应的 log_vars
        id_g_diags: ID 样本各层 g_diag（若提供，做对比）
        id_log_vars: ID 样本 log_vars

    Returns:
        包括：inverted layers, compressed layers, 各层方差等
    """
    L = len(g_diags)

    report = {
        "n_layers": L,
        "inverted_layers": [],
        "compressed_layers": [],
        "compressed_ratio": 0.0,
        "layer_details": [],
    }

    for l in range(L):
        g = g_diags[l]
        lv = log_vars[l]

        mean_g = g.mean().item()
        var_h = g.var().item()  # g_diag 的方差 → 信息量代理

        # 方向判断
        is_inverted = False
        if id_g_diags and l < len(id_g_diags):
            id_mean = id_g_diags[l].mean().item()
            # 如果 OOD g_diag < ID g_diag → 方向翻转
            is_inverted = mean_g < id_mean
        else:
            # 无 ID 参照时，依靠统计特征
            # 翻转特征：g_diag 的标准差极小（全接近 1）但仍集中偏低
            std_g = g.std().item()
            is_inverted = (mean_g < 1.01) and (std_g < 0.02)  # heuristic

        # 压缩判断：方差极小 且 g_diag 接近 1
        is_compressed = (var_h < 0.01) and abs(mean_g - 1.0) < 0.05

        detail = {
            "layer": l,
            "g_mean": round(mean_g, 4),
            "g_var": round(var_h, 6),
            "logvar_mean": round(lv.mean().item(), 4),
            "is_inverted": is_inverted,
            "is_compressed": is_compressed,
        }
        report["layer_details"].append(detail)

        if is_inverted:
            report["inverted_layers"].append(l)
        if is_compressed:
            report["compressed_layers"].append(l)

    report["compressed_ratio"] = len(report["compressed_layers"]) / max(L, 1)

    return report


def compression_analysis(
    g_diags: List[torch.Tensor],
) -> Dict:
    """LayerNorm 压缩效应的定量分析。

    测量每层 g_diag 的方差衰减，识别压缩 onset 层。
    """
    if not g_diags:
        return {}

    L = len(g_diags)
    variances = []
    means = []

    for l in range(L):
        g = g_diags[l]
        variances.append(g.var().item())
        means.append(g.mean().item())

    # 找压缩 onset：方差首次降到峰值的一半以下的层
    max_var = max(variances) if variances else 1.0
    compression_onset = None
    for l in range(L):
        if variances[l] < max_var * 0.3:
            compression_onset = l
            break

    # 方差衰减率
    if L >= 2:
        decay_rates = []
        for l in range(1, L):
            if variances[l - 1] > 1e-8:
                decay_rates.append(variances[l] / variances[l - 1])
        avg_decay = sum(decay_rates) / len(decay_rates) if decay_rates else 1.0
    else:
        avg_decay = 1.0

    return {
        "n_layers": L,
        "variances": [round(v, 6) for v in variances],
        "means": [round(m, 4) for m in means],
        "max_variance": round(max_var, 6),
        "compression_onset_layer": compression_onset,
        "avg_decay_rate": round(avg_decay, 4),
        "interpretation": (
            f"Layer {compression_onset} is compression onset. "
            f"Avg variance decay: {avg_decay:.3f} per layer."
            if compression_onset is not None
            else "No clear compression onset detected."
        ),
    }
