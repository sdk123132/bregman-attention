"""LambdaFlow 推理封装：提供高阶 API 供 CLI 和 FastAPI 共用。"""
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer, GPT2Config

from lambda_flow.models.lambda_transformer import LambdaTransformer
from lambda_flow.core.config import LambdaFlowConfig
from lambda_flow.utils.checkpoint import CheckpointManager
from lambda_flow.ood.signals import (
    compute_free_energy_gradient,
    compute_semantic_consistency,
    compute_g_diag_spikiness,
)


class LambdaFlowInference:
    """
    高阶推理封装：加载模型、预处理、推理、后处理。

    支持：
    - 单条文本检测
    - 批量检测
    - 逐 token 不确定性可视化数据
    - OOD 分数计算
    - 幻觉风险评级
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto",
        config: Optional[LambdaFlowConfig] = None,
    ):
        """加载检查点，初始化模型。

        Args:
            checkpoint_path: 检查点文件路径（相对或绝对）。
            device: 推理设备，'auto' 时自动选择 cuda > cpu。
            config: 可选配置对象，若 None 则从检查点元数据或默认配置构造。
        """
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.device = self._resolve_device(device)

        # 1. 先尝试只加载元数据，以推断 lambda_scale 和 config
        metadata = self._load_metadata_only(self.checkpoint_path)

        lambda_scale = metadata.get("lambda_scale", self._infer_lambda_scale_from_path(self.checkpoint_path))

        if config is not None:
            self.config = config
        elif "config" in metadata:
            self.config = LambdaFlowConfig.from_dict(metadata["config"])
        else:
            self.config = LambdaFlowConfig(lambda_scale=lambda_scale)

        from lambda_flow.models.lambda_transformer_v2 import LambdaTransformerV2

        # 2. 构建模型 — 根据检查点键名自动推断版本（v1 vs v2）
        gpt2_config = self.config.to_gpt2_config()
        state_dict_keys = set()
        try:
            payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            if isinstance(payload, dict) and "state_dict" in payload:
                payload = payload["state_dict"]
            if isinstance(payload, dict):
                state_dict_keys = set(payload.keys())
        except Exception:
            pass

        is_v2 = any(k.startswith("blocks.") for k in state_dict_keys)
        if is_v2:
            self.model = LambdaTransformerV2(
                gpt2_config,
                lambda_scale=self.config.lambda_scale,
                selective_ckpt_from=getattr(self.config, "checkpoint_layers_from", 6),
            ).to(self.device)
        else:
            self.model = LambdaTransformer(
                gpt2_config,
                lambda_scale=self.config.lambda_scale,
                num_layers=self.config.n_layer,
                use_cgl=self.config.use_cgl,
                shared_weights=self.config.shared_weights,
            ).to(self.device)

        # 3. 加载权重（兼容新旧检查点格式）
        CheckpointManager().load_checkpoint(self.model, self.checkpoint_path, device=self.device)
        self.model.eval()

        # 冻结嵌入层（与训练逻辑一致）
        for p in [self.model.wte, self.model.wpe]:
            p.requires_grad = False

        # 4. 初始化 tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # 5. 统计信息
        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.lambda_scale = self.config.lambda_scale

    @staticmethod
    def _resolve_device(device: str) -> str:
        """解析设备字符串：auto 时优先 cuda。"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    @staticmethod
    def _load_metadata_only(path: str) -> Dict[str, Any]:
        """仅加载检查点中的元数据，不加载模型权重。"""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict) and "metadata" in payload:
                return payload.get("metadata", {})
        except Exception:
            pass
        return {}

    @staticmethod
    def _infer_lambda_scale_from_path(path: str) -> float:
        """从文件名（如 lambda_0.1_checkpoint.pt）推断 lambda_scale。"""
        m = re.search(r"lambda_([0-9.]+)_", Path(path).name)
        if m:
            return float(m.group(1))
        return 0.1

    def _encode(self, text: str, max_length: int = 512) -> torch.Tensor:
        """将文本编码为 tensor，并移动到设备上。

        Args:
            text: 输入文本。
            max_length: 最大 token 数。

        Returns:
            形状为 ``[1, S]`` 的 LongTensor。
        """
        tokens = self.tokenizer.encode(
            text,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        return tokens.to(self.device)

    @torch.no_grad()
    def _run(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        """对单条文本执行推理，返回完整模型输出（含手动计算的 loss）。

        Args:
            text: 输入文本。
            max_length: 最大 token 数。

        Returns:
            字典，包含 ``loss``、``logits``、``g_diags``、``log_vars``、``input_ids``。
        """
        input_ids = self._encode(text, max_length)  # [1, S]
        outputs = self.model(input_ids, return_g_diag=True)
        logits = outputs["logits"]  # [1, S, V]

        # 手动计算 next-token prediction loss（模型未内置 offset）
        shifted_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
        shifted_labels = input_ids[:, 1:].contiguous().view(-1)
        loss = F.cross_entropy(shifted_logits, shifted_labels)

        return {
            "loss": loss,
            "logits": logits,
            "g_diags": outputs["g_diags"],
            "log_vars": outputs["log_vars"],
            "input_ids": input_ids,
        }

    def detect(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        """单条文本检测。返回完整信号字典。

        输出字段：
        - text: 原始文本
        - uncertainty_score: 整体不确定性分数（0-1）
        - ood_verdict: OOD 判定（正常/可疑/异常）
        - hallucination_risk: 幻觉风险等级（low/medium/high）
        - per_token_g_diag: 逐 token g_diag 均值（跨层平均）
        - ppl: 句子困惑度
        - cumulative_free_energy: 累积自由能
        - fe_peak: 自由能峰值跳跃
        - semantic_score: 语义一致性有效秩
        - layer_g_diag_means: 每层 g_diag 均值
        - lambda_scale: 模型 lambda 系数
        - num_layers: 层数

        Args:
            text: 输入文本。
            max_length: 最大 token 数。

        Returns:
            检测结果字典。
        """
        outputs = self._run(text, max_length)
        g_diags = outputs["g_diags"]  # [L, B, S, D]
        log_vars = outputs["log_vars"]
        logits = outputs["logits"]
        loss = outputs["loss"]

        L = g_diags.shape[0]

        # 困惑度
        ppl = math.exp(loss.item())

        # 逐 token g_diag（跨层平均）
        g_per_token = g_diags.mean(dim=0).mean(dim=-1)  # [B, S]
        per_token_g_diag = g_per_token[0].cpu().tolist()

        # 逐层 g_diag 均值
        layer_g_diag_means = [g_diags[i].mean().item() for i in range(L)]

        # 自由能梯度
        fe_dict = compute_free_energy_gradient(g_diags, log_vars, self.lambda_scale)
        cumulative_fe = fe_dict["cumulative_fe"][0].item()
        fe_peak = fe_dict["fe_peak"][0].item()

        # 语义一致性（最后一层）
        semantic_score = 0.0
        try:
            last_layer_g = g_diags[-1, 0].unsqueeze(0)  # [1, S, D]
            semantic_score = compute_semantic_consistency(last_layer_g).item()
        except Exception:
            pass

        # 整体不确定性分数（0-1，启发式组合）
        mean_g_dev = abs(sum(layer_g_diag_means) / L - 1.0)
        raw_score = (
            0.25 * min(1.0, mean_g_dev / max(self.lambda_scale, 1e-6))
            + 0.25 * min(1.0, cumulative_fe / 3.0)
            + 0.25 * min(1.0, semantic_score / 50.0)
            + 0.25 * min(1.0, ppl / 100.0)
        )
        uncertainty_score = float(min(1.0, max(0.0, raw_score)))

        # OOD 判定
        if uncertainty_score < 0.3:
            ood_verdict = "正常"
        elif uncertainty_score < 0.6:
            ood_verdict = "可疑"
        else:
            ood_verdict = "异常"

        # 幻觉风险
        hallucination_risk = self._compute_hallucination_risk(g_diags, log_vars, fe_dict)

        return {
            "text": text,
            "uncertainty_score": uncertainty_score,
            "ood_verdict": ood_verdict,
            "hallucination_risk": hallucination_risk,
            "per_token_g_diag": per_token_g_diag,
            "ppl": ppl,
            "cumulative_free_energy": cumulative_fe,
            "fe_peak": fe_peak,
            "semantic_score": semantic_score,
            "layer_g_diag_means": layer_g_diag_means,
            "lambda_scale": self.lambda_scale,
            "num_layers": L,
        }

    def batch_detect(
        self,
        texts: List[str],
        batch_size: int = 4,
        max_length: int = 512,
    ) -> List[Dict[str, Any]]:
        """批量检测。

        由于当前 ``LambdaTransformer`` 未显式支持变长序列的 padding mask，
        实际实现按单条顺序处理，但接口保留 ``batch_size`` 参数以便后续优化。

        Args:
            texts: 文本列表。
            batch_size: 每次处理的文本数（仅影响进度粒度）。
            max_length: 最大序列长度。

        Returns:
            每条文本的检测结果列表。
        """
        results: List[Dict[str, Any]] = []
        for idx, text in enumerate(texts):
            results.append(self.detect(text, max_length=max_length))
            if (idx + 1) % batch_size == 0:
                print(f"  processed {idx + 1}/{len(texts)}")
        return results

    def get_uncertainty_map(self, text: str, max_length: int = 512) -> Dict[str, Any]:
        """返回逐 token 逐层的不确定性数据，用于前端可视化。

        Args:
            text: 输入文本。
            max_length: 最大序列长度。

        Returns:
            字典，包含：
            - tokens: token 字符串列表
            - layers: 每层逐 token 的 g_diag_mean / g_diag_std / log_var_mean
            - text: 原始文本
            - lambda_scale: 模型 lambda 系数
        """
        outputs = self._run(text, max_length)
        g_diags = outputs["g_diags"]  # [L, B, S, D]
        log_vars = outputs["log_vars"]
        input_ids = outputs["input_ids"]  # [1, S]

        tokens = [self.tokenizer.decode([tok_id]) for tok_id in input_ids[0].cpu().tolist()]

        L, B, S, D = g_diags.shape
        assert B == 1, "uncertainty_map 仅支持单条文本"

        layers = []
        for l in range(L):
            g = g_diags[l, 0]  # [S, D]
            g_mean_per_token = g.mean(dim=-1).cpu().tolist()
            g_std_per_token = g.std(dim=-1).cpu().tolist()

            log_var = log_vars[l, 0]  # [S, D]
            log_var_mean_per_token = log_var.mean(dim=-1).cpu().tolist()

            layers.append({
                "layer_idx": l,
                "g_diag_mean": g_mean_per_token,
                "g_diag_std": g_std_per_token,
                "log_var_mean": log_var_mean_per_token,
            })

        return {
            "tokens": tokens,
            "layers": layers,
            "text": text,
            "lambda_scale": self.lambda_scale,
        }

    def get_ood_score(self, text: str, signal_type: str = "auto") -> Dict[str, Any]:
        """计算 OOD 分数。支持信号类型选择。

        Args:
            text: 输入文本。
            signal_type: 信号类型，可选 ``'g_diag'``、``'free_energy'``、``'auto'``。

        Returns:
            字典，包含 ood_score、verdict、信号分解和逐层均值。
        """
        outputs = self._run(text)
        g_diags = outputs["g_diags"]
        log_vars = outputs["log_vars"]

        L = g_diags.shape[0]

        # 基础信号：g_diag 偏离身份度量 1.0
        layer_means = [g_diags[i].mean().item() for i in range(L)]
        mean_deviation = abs(sum(layer_means) / L - 1.0)

        # 自由能信号
        fe_dict = compute_free_energy_gradient(g_diags, log_vars, self.lambda_scale)
        cumulative_fe = fe_dict["cumulative_fe"][0].item()
        fe_peak = fe_dict["fe_peak"][0].item()

        signals = {
            "g_diag_deviation": mean_deviation,
            "cumulative_free_energy": cumulative_fe,
            "fe_peak": fe_peak,
        }

        # 综合 OOD 分数（0-1）
        if signal_type == "g_diag":
            score = min(1.0, mean_deviation / max(self.lambda_scale, 1e-6))
        elif signal_type == "free_energy":
            score = min(1.0, cumulative_fe / 3.0)
        elif signal_type == "auto":
            score = (
                0.5 * min(1.0, mean_deviation / max(self.lambda_scale, 1e-6))
                + 0.5 * min(1.0, cumulative_fe / 3.0)
            )
        else:
            score = (
                0.4 * min(1.0, mean_deviation / max(self.lambda_scale, 1e-6))
                + 0.3 * min(1.0, cumulative_fe / 3.0)
                + 0.3 * min(1.0, fe_peak / 2.0)
            )

        score = float(min(1.0, max(0.0, score)))

        if score < 0.3:
            verdict = "正常"
        elif score < 0.6:
            verdict = "可疑"
        else:
            verdict = "异常"

        return {
            "ood_score": score,
            "verdict": verdict,
            "signal_type": signal_type,
            "signals": signals,
            "layer_means": layer_means,
        }

    def get_hallucination_risk(self, text: str) -> str:
        """返回幻觉风险等级：low / medium / high。

        基于自由能梯度和语义一致性信号（如果存在），
        降级方案使用 g_diag 的层间梯度 + g_diag_mean 组合。

        Args:
            text: 输入文本。

        Returns:
            风险等级字符串。
        """
        outputs = self._run(text)
        g_diags = outputs["g_diags"]
        log_vars = outputs["log_vars"]
        fe_dict = compute_free_energy_gradient(g_diags, log_vars, self.lambda_scale)
        return self._compute_hallucination_risk(g_diags, log_vars, fe_dict)

    def _compute_hallucination_risk(
        self,
        g_diags: torch.Tensor,
        log_vars: torch.Tensor,
        fe_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> str:
        """内部方法：计算幻觉风险等级。

        Args:
            g_diags: 模型输出的 g_diags，形状 ``[L, B, S, D]``。
            log_vars: 模型输出的 log_vars，形状 ``[L, B, S, D]``。
            fe_dict: 预计算的自由能字典（可选，为 None 时重新计算）。

        Returns:
            风险等级：'low'、'medium'、'high'。
        """
        if fe_dict is None:
            fe_dict = compute_free_energy_gradient(g_diags, log_vars, self.lambda_scale)

        cumulative_fe = fe_dict["cumulative_fe"][0].item()
        fe_peak = fe_dict["fe_peak"][0].item()

        # 尖峰度（最后一层）
        spikiness = 0.0
        try:
            spikiness = compute_g_diag_spikiness(g_diags[-1])[0].item()
        except Exception:
            pass

        # 语义一致性（最后一层）
        semantic_score = 0.0
        try:
            semantic_score = compute_semantic_consistency(g_diags[-1, 0].unsqueeze(0)).item()
        except Exception:
            pass

        # 综合评分（0-1）
        score = (
            0.35 * min(1.0, cumulative_fe / 2.0)
            + 0.25 * min(1.0, fe_peak / 1.0)
            + 0.25 * min(1.0, spikiness / 5.0)
            + 0.15 * min(1.0, semantic_score / 50.0)
        )

        if score < 0.3:
            return "low"
        elif score < 0.6:
            return "medium"
        else:
            return "high"

    def get_model_info(self) -> Dict[str, Any]:
        """返回当前加载模型的信息。

        Returns:
            包含 checkpoint_path、lambda_scale、num_layers、num_params、
            sparse_strategy、device、model_class 的字典。
        """
        return {
            "checkpoint_path": self.checkpoint_path,
            "lambda_scale": self.lambda_scale,
            "num_layers": self.config.n_layer,
            "num_params": self.num_params,
            "sparse_strategy": self.config.sparse_config.strategy,
            "device": str(self.device),
            "model_class": self.model.__class__.__name__,
        }
