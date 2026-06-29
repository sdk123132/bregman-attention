"""LambdaFlow OOD 检测器模块。"""
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from lambda_flow.ood.signals import (
    GDiagExtractor,
    AttentionExtractor,
    extract_g_diag_per_layer,
    extract_enhanced_signals_per_layer,
    compute_free_energy_gradient,
    compute_semantic_consistency,
    free_energy_gradient_signal,
    semantic_consistency_signal,
)



class OODDetector:
    """OOD 检测器，封装 g_diag vs attention 对比逻辑。

    支持多种信号组合，自动搜索最佳层与信号。
    """

    def __init__(self):
        self.results: Dict[str, Any] = {}

    @staticmethod
    def compute_auroc(
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        signal_name: str,
    ) -> float:
        """计算单一信号的 AUROC。

        Args:
            id_signals: ID 样本信号列表。
            ood_signals: OOD 样本信号列表。
            signal_name: 信号键名。

        Returns:
            AUROC 值。若信号方向反转，自动取 ``1 - auroc``。
        """
        id_scores = [s[signal_name] for s in id_signals]
        ood_scores = [s[signal_name] for s in ood_signals]
        labels = [0] * len(id_scores) + [1] * len(ood_scores)
        scores = id_scores + ood_scores
        auroc = roc_auc_score(labels, scores)
        return max(auroc, 1 - auroc)

    @staticmethod
    def find_best_signal(
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        prefix: str = "g_",
    ) -> Tuple[str, int, float]:
        """在候选信号中搜索最佳 AUROC。

        Args:
            id_signals: ID 样本信号列表。
            ood_signals: OOD 样本信号列表。
            prefix: 信号前缀，如 ``g_`` 或 ``attn_``。

        Returns:
            (best_signal_name, best_layer, best_auroc) 元组。
        """
        best_auroc = 0.0
        best_signal = None
        best_layer = None
        sample_keys = list(id_signals[0].keys())
        signal_names = [k for k in sample_keys if k.startswith(prefix)]
        for sig_name in signal_names:
            try:
                auroc = OODDetector.compute_auroc(id_signals, ood_signals, sig_name)
                if auroc > best_auroc:
                    best_auroc = auroc
                    best_signal = sig_name
                    best_layer = int(sig_name.split("_L")[-1])
            except Exception:
                continue
        return best_signal, best_layer, best_auroc

    def compare_signals(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        """对比 g_diag 与 Attention 信号在 OOD 检测上的性能。

        Returns:
            包含 ``attention_best``、``gdiag_best``、``delta`` 的结果字典。
        """
        best_attn_sig, best_attn_layer, best_attn_auroc = self.find_best_signal(
            id_signals, ood_signals, prefix="attn_"
        )
        best_g_sig, best_g_layer, best_g_auroc = self.find_best_signal(
            id_signals, ood_signals, prefix="g_"
        )

        self.results = {
            "attention_best": {
                "signal": best_attn_sig,
                "layer": best_attn_layer,
                "auroc": best_attn_auroc,
            },
            "gdiag_best": {
                "signal": best_g_sig,
                "layer": best_g_layer,
                "auroc": best_g_auroc,
            },
            "delta": best_g_auroc - best_attn_auroc,
        }
        return self.results

    def evaluate_layer_by_layer(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        num_layers: int = 12,
        signals: Optional[List[str]] = None,
    ) -> Dict[int, Dict[str, float]]:
        """逐层评估多个信号的 AUROC。

        Args:
            id_signals: ID 样本信号列表。
            ood_signals: OOD 样本信号列表。
            num_layers: 层数。
            signals: 要评估的信号键名列表（不含层后缀）。
                     默认 ``["g_mean", "g_max", "g_std", "attn_entropy", "attn_max"]``。

        Returns:
            字典 ``{layer_idx: {signal: auroc, ...}}``。
        """
        if signals is None:
            signals = ["g_mean", "g_max", "g_std", "attn_entropy", "attn_max"]

        per_layer: Dict[int, Dict[str, float]] = {}
        for layer in range(num_layers):
            per_layer[layer] = {}
            for sig in signals:
                key = f"{sig}_L{layer}"
                if key in id_signals[0]:
                    try:
                        per_layer[layer][sig] = self.compute_auroc(
                            id_signals, ood_signals, key
                        )
                    except Exception:
                        per_layer[layer][sig] = 0.0
        return per_layer

    def get_verdict(self, threshold: float = 0.1) -> str:
        """根据对比结果给出定性结论。"""
        if "gdiag_best" not in self.results:
            return "No results available. Run compare_signals() first."
        g_auroc = self.results["gdiag_best"]["auroc"]
        a_auroc = self.results["attention_best"]["auroc"]
        delta = self.results["delta"]
        if g_auroc > a_auroc + threshold:
            return f"g_diag is significantly stronger: {g_auroc:.4f} vs {a_auroc:.4f}"
        elif g_auroc > a_auroc:
            return f"g_diag is moderately stronger: {g_auroc:.4f} vs {a_auroc:.4f}"
        else:
            return f"Unexpected - g_diag not stronger than Attention: {g_auroc:.4f} vs {a_auroc:.4f}"


# ============================================================================
# 增强检测器：自适应加权 OOD 检测（Coder 2 — HaluEval 增强）
# ============================================================================

class EnhancedOODDetector:
    """增强 OOD 检测器，融合自由能梯度、语义一致性、不匹配与尖峰信号。

    核心设计：
    - **Code-OOD**（局部统计异常）对 ``g_diag_mean`` 敏感，中层最佳。
    - **HaluEval**（全局语义幻觉）对 ``semantic_consistency``、
      ``uncertainty_mismatch`` 与 ``spikiness`` 敏感，早期层（0-2）最佳。
    - 检测器自动搜索所有信号，并在逐层评估表中展示最佳独立信号。

    通过自适应加权与信号搜索，实现两种 OOD 类型的统一提升。
    """

    def __init__(
        self,
        signal_weights: Optional[Dict[str, float]] = None,
        search_layers: Optional[range] = None,
    ):
        self.signal_weights = signal_weights or {
            "g_mean": 0.10,
            "g_std": 0.10,
            "g_max": 0.10,
            "fe_cumulative": 0.15,
            "semantic_consistency": 0.25,
            "uncertainty_mismatch": 0.15,
            "spikiness": 0.15,
            "traj_var": 0.00,
        }
        self.search_layers = search_layers or range(12)
        self.results: Dict[str, Any] = {}

    @staticmethod
    def _compute_auroc(
        id_scores: np.ndarray,
        ood_scores: np.ndarray,
    ) -> float:
        """计算 AUROC，自动处理方向反转。"""
        labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        scores = np.concatenate([id_scores, ood_scores])
        auroc = roc_auc_score(labels, scores)
        return max(auroc, 1.0 - auroc)

    @torch.no_grad()
    def extract_signals(
        self,
        model,
        dataloader,
        device: str,
        num_layers: int = 12,
    ) -> List[Dict[str, float]]:
        """提取每个样本的增强信号字典列表。

        Returns:
            列表长度为样本数，每个元素为 ``{signal_name: value}``。
        """
        raw = extract_enhanced_signals_per_layer(model, dataloader, device, num_layers)
        num_samples = len(raw["g_mean"][0])

        all_keys = [
            "g_mean", "g_std", "g_max",
            "fe_cumulative", "semantic_consistency",
            "uncertainty_mismatch", "spikiness", "traj_var",
        ]

        # 转置：从 [layer][sample] -> [sample][layer]
        samples: List[Dict[str, float]] = []
        for i in range(num_samples):
            sample_signals = {}
            for layer in self.search_layers:
                for key in all_keys:
                    sample_signals[f"{key}_L{layer}"] = raw[key][layer][i]
            samples.append(sample_signals)
        return samples

    def _get_combined_scores(
        self,
        signals: List[Dict[str, float]],
        layer: int,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """对指定层，按权重融合信号。"""
        w = weights or self.signal_weights
        keys = [k for k in w.keys() if w[k] != 0.0]
        combined = np.zeros(len(signals))
        for key in keys:
            arr = np.array([s[f"{key}_L{layer}"] for s in signals])
            combined += w[key] * arr
        return combined

    def find_best_layer_and_signal(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        mode: str = "search",
    ) -> Tuple[int, str, float, Dict[str, float]]:
        """搜索最佳层与最佳信号组合。

        Args:
            id_signals: ID 样本信号列表。
            ood_signals: OOD 样本信号列表。
            mode: ``"search"`` 搜索所有独立信号与融合组合；
                  ``"combined"`` 只搜索融合组合。

        Returns:
            (best_layer, best_signal_name, best_auroc, best_weights)
        """
        best_auroc = 0.0
        best_layer = 0
        best_name = "combined"
        best_weights = self.signal_weights.copy()

        all_signal_keys = [
            "g_mean", "g_std", "g_max",
            "fe_cumulative", "semantic_consistency",
            "uncertainty_mismatch", "spikiness", "traj_var",
        ]

        for layer in self.search_layers:
            if mode == "search":
                # 1. 搜索所有独立信号
                for key in all_signal_keys:
                    id_scores = np.array([s[f"{key}_L{layer}"] for s in id_signals])
                    ood_scores = np.array([s[f"{key}_L{layer}"] for s in ood_signals])
                    auroc = self._compute_auroc(id_scores, ood_scores)
                    if auroc > best_auroc:
                        best_auroc = auroc
                        best_layer = layer
                        best_name = key
                        best_weights = {k: 1.0 if k == key else 0.0 for k in all_signal_keys}

                # 2. 搜索融合组合
                id_scores = self._get_combined_scores(id_signals, layer)
                ood_scores = self._get_combined_scores(ood_signals, layer)
                auroc = self._compute_auroc(id_scores, ood_scores)
                if auroc > best_auroc:
                    best_auroc = auroc
                    best_layer = layer
                    best_name = "combined"
                    best_weights = self.signal_weights.copy()
            else:
                # 只搜索融合组合
                id_scores = self._get_combined_scores(id_signals, layer)
                ood_scores = self._get_combined_scores(ood_signals, layer)
                auroc = self._compute_auroc(id_scores, ood_scores)
                if auroc > best_auroc:
                    best_auroc = auroc
                    best_layer = layer
                    best_name = "combined"
                    best_weights = self.signal_weights.copy()

        return best_layer, best_name, best_auroc, best_weights

    def _compute_mahalanobis_auroc(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        layer: int,
        feature_keys: List[str] = None,
        reg: float = 1e-3,
    ) -> float:
        """基于 ID 特征统计的 Mahalanobis 距离异常分数 AUROC。

        理论基础：正常样本的 g_diag 多特征联合分布形成一个“正常流形”，
        幻觉/OOD 样本偏离该流形，Mahalanobis 距离更大。
        使用 ID 数据的均值与正则化协方差矩阵估计，对特征尺度不敏感。

        Args:
            id_signals: ID 样本信号列表。
            ood_signals: OOD 样本信号列表。
            layer: 层索引。
            feature_keys: 使用的特征键名列表（不含层后缀）。
            reg: 协方差正则化系数。

        Returns:
            Mahalanobis 距离作为 OOD 分数的 AUROC。
        """
        if feature_keys is None:
            feature_keys = [
                "g_mean", "g_std", "g_max",
                "fe_cumulative", "semantic_consistency",
                "uncertainty_mismatch", "spikiness", "traj_var",
            ]

        # 收集特征矩阵
        X_id = np.array([
            [s[f"{k}_L{layer}"] for k in feature_keys]
            for s in id_signals
        ], dtype=np.float64)
        X_ood = np.array([
            [s[f"{k}_L{layer}"] for k in feature_keys]
            for s in ood_signals
        ], dtype=np.float64)

        # 标准化（防止特征尺度差异）
        mu = X_id.mean(axis=0)
        sigma = X_id.std(axis=0) + 1e-8
        X_id_norm = (X_id - mu) / sigma
        X_ood_norm = (X_ood - mu) / sigma

        # 协方差矩阵与正则化求逆
        cov = np.cov(X_id_norm, rowvar=False)
        cov_reg = cov + reg * np.eye(cov.shape[0])
        try:
            inv_cov = np.linalg.inv(cov_reg)
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(cov_reg)

        # Mahalanobis 距离
        def mahal_dist(X):
            d = X - X_id_norm.mean(axis=0)
            return np.sqrt(np.sum(d @ inv_cov * d, axis=1))

        id_scores = mahal_dist(X_id_norm)
        ood_scores = mahal_dist(X_ood_norm)
        return self._compute_auroc(id_scores, ood_scores)

    def evaluate_all_layers(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        num_layers: int = 12,
    ) -> Dict[int, Dict[str, float]]:
        """逐层评估各独立信号、融合信号与 Mahalanobis 距离的 AUROC。"""
        all_signal_keys = [
            "g_mean", "g_std", "g_max",
            "fe_cumulative", "semantic_consistency",
            "uncertainty_mismatch", "spikiness", "traj_var",
        ]
        per_layer: Dict[int, Dict[str, float]] = {}
        for layer in range(num_layers):
            per_layer[layer] = {}
            for key in all_signal_keys:
                id_scores = np.array([s[f"{key}_L{layer}"] for s in id_signals])
                ood_scores = np.array([s[f"{key}_L{layer}"] for s in ood_signals])
                per_layer[layer][key] = self._compute_auroc(id_scores, ood_scores)
            # 融合
            id_scores = self._get_combined_scores(id_signals, layer)
            ood_scores = self._get_combined_scores(ood_signals, layer)
            per_layer[layer]["combined"] = self._compute_auroc(id_scores, ood_scores)
            # Mahalanobis
            try:
                per_layer[layer]["mahal"] = self._compute_mahalanobis_auroc(
                    id_signals, ood_signals, layer
                )
            except Exception:
                per_layer[layer]["mahal"] = 0.0
        return per_layer

    def compare_with_baseline(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        mode: str = "search",
    ) -> Dict[str, Any]:
        """对比基线（g_diag_mean）与增强检测器。

        Args:
            mode: ``"search"`` 允许独立信号入选最佳；
                  ``"combined"`` 强制使用融合组合。

        Returns:
            结果字典，包含 ``baseline``、``enhanced``、``improvement``、``mahal``。
        """
        # 基线：搜索 g_mean 最佳层
        baseline_auroc = 0.0
        baseline_layer = 0
        for layer in self.search_layers:
            id_scores = np.array([s[f"g_mean_L{layer}"] for s in id_signals])
            ood_scores = np.array([s[f"g_mean_L{layer}"] for s in ood_signals])
            auroc = self._compute_auroc(id_scores, ood_scores)
            if auroc > baseline_auroc:
                baseline_auroc = auroc
                baseline_layer = layer

        # 增强（原有信号搜索）
        enh_layer, enh_name, enh_auroc, enh_weights = self.find_best_layer_and_signal(
            id_signals, ood_signals, mode=mode
        )

        # Mahalanobis 距离搜索
        mahal_best_auroc = 0.0
        mahal_best_layer = 0
        for layer in self.search_layers:
            try:
                auroc = self._compute_mahalanobis_auroc(id_signals, ood_signals, layer)
                if auroc > mahal_best_auroc:
                    mahal_best_auroc = auroc
                    mahal_best_layer = layer
            except Exception:
                continue

        # 最终增强取最佳（原有信号 vs Mahalanobis）
        final_best = {
            "signal": enh_name,
            "layer": int(enh_layer),
            "auroc": float(enh_auroc),
            "weights": enh_weights,
        }
        if mahal_best_auroc > enh_auroc:
            final_best = {
                "signal": "mahal",
                "layer": int(mahal_best_layer),
                "auroc": float(mahal_best_auroc),
                "weights": {},
            }

        self.results = {
            "baseline": {
                "signal": "g_mean",
                "layer": int(baseline_layer),
                "auroc": float(baseline_auroc),
            },
            "enhanced": final_best,
            "mahal": {
                "layer": int(mahal_best_layer),
                "auroc": float(mahal_best_auroc),
            },
            "improvement": float(final_best["auroc"] - baseline_auroc),
            "per_layer": self.evaluate_all_layers(id_signals, ood_signals),
        }
        return self.results


# ============================================================================
# 自适应检测器：继承 OODDetector，支持自由能梯度 + 语义一致性 + 自适应权重
# ============================================================================

class AdaptiveOODDetector(OODDetector):
    """自适应加权 OOD 检测器，支持多种信号组合。

    继承 ``OODDetector``，增加：
    - 自由能梯度信号（层间自由能累积）。
    - 语义一致性信号（token 间结构度量）。
    - 自适应信号选择（根据输入类型自动选择最佳信号组合）。

    核心洞察：
    - **Code-OOD**：局部 ``g_diag`` 均值足够（Layer 2-3 最佳）。
    - **HaluEval**：需要层间自由能梯度 + 深层语义一致性（Layer 6-9 最佳）。
    """

    def __init__(
        self,
        signal_weights: Optional[Dict[str, float]] = None,
        auto_select: bool = False,
    ):
        """
        Args:
            signal_weights: 信号名称 -> 权重字典。默认：
                ``{'g_diag_mean': 0.25, 'g_diag_grad': 0.25,
                   'free_energy_cum': 0.25, 'semantic_consistency': 0.25}``
            auto_select: 如果 ``True``，根据信号方差自动选择高区分度信号。
        """
        super().__init__()
        self.signal_weights = signal_weights or {
            "g_diag_mean": 0.25,
            "g_diag_grad": 0.25,
            "free_energy_cum": 0.25,
            "semantic_consistency": 0.25,
        }
        self.auto_select = auto_select
        self.selected_weights: Optional[Dict[str, float]] = None

    @torch.no_grad()
    def extract_all_signals(self, model_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """提取所有信号（包括原有信号 + 新信号）。

        Args:
            model_outputs: 模型前向输出字典，至少包含：
                - ``g_diags``: ``[L, B, S, D]``
                - ``log_vars``: ``[L, B, S, D]``

        Returns:
            信号字典，键包括：
            - ``g_diag_mean``: ``[B]`` 所有层 g_diag 偏离 1 的均值。
            - ``g_diag_grad``: ``[B]`` 层间 g_diag 均值的平均绝对变化率。
            - ``free_energy_cum``: ``[B]`` 累积自由能（取最后一层）。
            - ``semantic_consistency``: ``[B]`` 平均语义一致性分数。
        """
        g_diags = model_outputs["g_diags"]  # [L, B, S, D]
        log_vars = model_outputs["log_vars"]  # [L, B, S, D]

        L, B, S, D = g_diags.shape

        # g_diag_mean: 所有层、token、维度上的平均偏离
        g_diag_mean = (g_diags - 1.0).mean(dim=[0, 2, 3])  # [B]

        # g_diag_grad: 层间均值的平均绝对变化率
        g_mean_per_layer = (g_diags - 1.0).mean(dim=[2, 3])  # [L, B]
        g_diag_grad = (g_mean_per_layer[1:] - g_mean_per_layer[:-1]).abs().mean(dim=0)  # [B]

        # 自由能梯度信号
        fe_dict = free_energy_gradient_signal(g_diags, log_vars)
        free_energy_cum = fe_dict["cumulative_fe"]  # [B]

        # 语义一致性：逐层计算后平均
        sem_scores = []
        for layer_idx in range(L):
            g = g_diags[layer_idx]  # [B, S, D]
            sem_dict = semantic_consistency_signal(g)
            sem_scores.append(sem_dict["consistency_score"])  # [B]
        semantic_consistency = torch.stack(sem_scores, dim=0).mean(dim=0)  # [B]

        return {
            "g_diag_mean": g_diag_mean,
            "g_diag_grad": g_diag_grad,
            "free_energy_cum": free_energy_cum,
            "semantic_consistency": semantic_consistency,
        }

    def compute_composite_score(self, signals: Dict[str, torch.Tensor]) -> torch.Tensor:
        """根据权重计算综合 OOD 分数。

        Args:
            signals: ``extract_all_signals`` 返回的信号字典。

        Returns:
            ``[B]`` 综合分数，越高越 OOD。
        """
        weights = self.selected_weights if self.selected_weights is not None else self.signal_weights
        score = torch.zeros_like(signals["g_diag_mean"])
        for key, w in weights.items():
            if key in signals:
                score = score + w * signals[key]
        return score

    def auto_select_weights(
        self,
        id_signals: List[Dict[str, float]],
        ood_signals: List[Dict[str, float]],
        min_auroc: float = 0.6,
    ) -> Dict[str, float]:
        """自动选择信号：对 ID 和 OOD 样本，计算各信号的 AUROC，
        选择 AUROC > 0.6 的信号，按 AUROC 加权。

        Args:
            id_signals: ID 样本信号列表（每个元素为信号字典）。
            ood_signals: OOD 样本信号列表（每个元素为信号字典）。
            min_auroc: 信号入选阈值（默认 0.6）。

        Returns:
            选中的信号权重字典。若所有信号均低于阈值，则回退到原始权重。
        """
        all_keys = set(id_signals[0].keys())
        auroc_scores: Dict[str, float] = {}

        for key in all_keys:
            try:
                id_vals = np.array([s[key] for s in id_signals])
                ood_vals = np.array([s[key] for s in ood_signals])
                labels = np.concatenate([np.zeros(len(id_vals)), np.ones(len(ood_vals))])
                scores = np.concatenate([id_vals, ood_vals])
                auroc = roc_auc_score(labels, scores)
                auroc = max(auroc, 1.0 - auroc)
                auroc_scores[key] = auroc
            except Exception:
                continue

        selected = {k: v for k, v in auroc_scores.items() if v >= min_auroc}
        if not selected:
            self.selected_weights = self.signal_weights.copy()
            return self.selected_weights

        total = sum(selected.values())
        self.selected_weights = {k: v / total for k, v in selected.items()}
        return self.selected_weights

