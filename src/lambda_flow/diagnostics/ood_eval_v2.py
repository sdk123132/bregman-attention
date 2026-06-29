"""Λ-Flow v2 批量 OOD 评估管线。

核心优化：批量推理替代逐样本，缓存 g_diags 避免重复 forward。
"""
import torch
import json
import os
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from dataclasses import dataclass


@dataclass
class OODEvalConfig:
    """OOD 评估配置。"""
    batch_size: int = 16
    max_seq_len: int = 256
    num_id_samples: int = 500
    num_ood_samples: int = 500
    lambda_values: List[float] = None
    cache_dir: Optional[str] = None
    no_flip: bool = True

    def __post_init__(self):
        if self.lambda_values is None:
            self.lambda_values = [0.0, 0.01, 0.05, 0.10, 0.30]


class BatchedOODEvaluator:
    """批量 OOD 评估器。

    使用方式：
        evaluator = BatchedOODEvaluator(config)
        results = evaluator.evaluate_all(
            model_loader=lambda lam: load_model(lam),
            id_samples=id_texts,
            ood_samples={"gsm8k": gsm8k_texts, "code": code_texts},
            tokenizer=tokenizer,
        )
    """

    def __init__(self, config: OODEvalConfig = None):
        self.config = config or OODEvalConfig()

    def _batch_extract_g_mean(
        self,
        model,
        texts: List[str],
        tokenizer,
    ) -> Dict[int, np.ndarray]:
        """批量提取各层 g_mean。

        Returns:
            {layer_idx: [g_mean_per_sample]} — 每层一个 numpy array [N]
        """
        model.eval()
        device = next(model.parameters()).device

        all_g_means = {}

        for i in range(0, len(texts), self.config.batch_size):
            batch_texts = texts[i:i + self.config.batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, return_g_diag=True)

            g_diags = outputs["g_diags"]  # [L, B, S, D]
            if g_diags is None:
                continue

            L = g_diags.shape[0]
            B = g_diags.shape[1]

            # 每个样本的 g_mean（排除 pad token）
            for b in range(B):
                valid_len = attn_mask[b].sum().item()
                if valid_len == 0:
                    continue

                for layer in range(L):
                    g_valid = g_diags[layer, b, :valid_len, :]
                    g_mean = g_valid.mean().item()

                    if layer not in all_g_means:
                        all_g_means[layer] = []
                    all_g_means[layer].append(g_mean)

        # 转 numpy
        return {
            layer: np.array(vals, dtype=np.float32)
            for layer, vals in all_g_means.items()
        }

    def _compute_auroc_no_flip(
        self,
        id_scores: np.ndarray,
        ood_scores: np.ndarray,
    ) -> float:
        """计算不翻转的 AUROC。"""
        labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        scores = np.concatenate([id_scores, ood_scores])
        return roc_auc_score(labels, scores)

    def evaluate_single_lambda(
        self,
        model,
        id_texts: List[str],
        ood_texts: Dict[str, List[str]],
        tokenizer,
        lambda_scale: float,
    ) -> Dict[str, Any]:
        """对单个 λ 值做完整 OOD 评估。

        Returns:
            {
                "lambda": float,
                "tasks": {task_name: {layer_l: auroc, ..., "best_layer": l, "best_auroc": v}},
                "layer_details": {task_name: {layer_l: {"auroc": v, "direction": "normal"/"inverted"}}},
            }
        """
        print(f"  Extracting g_mean for ID samples (λ={lambda_scale})...")
        id_g_means = self._batch_extract_g_mean(model, id_texts, tokenizer)
        if not id_g_means:
            return {"lambda": lambda_scale, "error": "no g_means extracted"}

        results = {"lambda": lambda_scale, "tasks": {}, "layer_details": {}}

        for task_name, ood_texts_list in ood_texts.items():
            print(f"  Extracting g_mean for OOD={task_name}...")
            ood_g_means = self._batch_extract_g_mean(model, ood_texts_list, tokenizer)

            task_result = {}
            task_details = {}

            for layer in sorted(id_g_means.keys()):
                if layer not in ood_g_means:
                    continue

                auroc = self._compute_auroc_no_flip(
                    id_g_means[layer], ood_g_means[layer]
                )

                id_mean = id_g_means[layer].mean()
                ood_mean = ood_g_means[layer].mean()
                direction = "normal" if ood_mean >= id_mean else "inverted"

                task_result[f"layer_{layer}"] = round(auroc, 4)
                task_details[f"layer_{layer}"] = {
                    "auroc": round(auroc, 4),
                    "direction": direction,
                    "id_mean": round(float(id_mean), 4),
                    "ood_mean": round(float(ood_mean), 4),
                }

            # 找最佳层（仅 normal 方向，或选最高 auroc）
            best_layer = max(
                range(len(task_result)),
                key=lambda l: task_result[f"layer_{l}"],
            )
            task_result["best_layer"] = best_layer
            task_result["best_auroc"] = task_result[f"layer_{best_layer}"]

            results["tasks"][task_name] = task_result
            results["layer_details"][task_name] = task_details

        return results

    def evaluate_all(
        self,
        model_loader,
        id_texts: List[str],
        ood_texts: Dict[str, List[str]],
        tokenizer,
    ) -> Dict[float, Dict]:
        """对所有 λ 值做评估。

        Args:
            model_loader: lambda lam -> model 的函数
            id_texts: ID 样本文本列表
            ood_texts: {"task_name": [texts]} 的字典
            tokenizer: HuggingFace tokenizer

        Returns:
            {lambda_scale: result_dict}
        """
        all_results = {}

        for lam in tqdm(self.config.lambda_values, desc="Scanning λ"):
            model = model_loader(lam)
            if model is None:
                continue

            result = self.evaluate_single_lambda(
                model, id_texts, ood_texts, tokenizer, lam
            )
            all_results[lam] = result

            # 清理显存
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_results

    def save_results(self, results: Dict, path: str):
        """保存评估结果到 JSON。"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {path}")


def generate_summary_table(results: Dict) -> str:
    """从评估结果生成 Markdown 表格。"""
    if not results:
        return "No results"

    lam_values = sorted(results.keys())
    task_names = []
    for lam in lam_values:
        if "tasks" in results[lam]:
            task_names = list(results[lam]["tasks"].keys())
            break

    lines = []
    header = "| λ | " + " | ".join(task_names) + " |"
    lines.append(header)
    lines.append("|" + "|".join(["---"] * (len(task_names) + 1)) + "|")

    for lam in lam_values:
        r = results[lam]
        if "tasks" not in r:
            continue
        row = f"| {lam} |"
        for task in task_names:
            if task in r["tasks"]:
                row += f" {r['tasks'][task].get('best_auroc', 'N/A')} |"
            else:
                row += " N/A |"
        lines.append(row)

    return "\n".join(lines)
