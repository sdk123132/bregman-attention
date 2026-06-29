"""Ricci 流度量演化 — 学习优化度量预测器参数。

Ricci 流方程：∂_t g = -2 Ric(g)

在对角度量近似下，标量曲率 R = Σ_μ Ric_{μμ} / g_{μμ}。
演化目标：将度量预测器更新到使局部曲率最小化（流形"平滑"）。

实现策略：
    1. 冻结模型骨干，仅训练 metric_predictor
    2. 对每个输入 batch，计算标量曲率 R
    3. 以 R 的 L2 范数作为 loss，反向传播更新 metric_predictor 参数
    4. 这等价于沿 Ricci 流方向做一步梯度下降
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Iterator
from tqdm import tqdm
import numpy as np


class RicciFlowEvolver:
    """Ricci 流度量演化器 — 实际更新 metric_predictor 参数。

    使用方式:
        evolver = RicciFlowEvolver(model, lr=0.001)
        loss = evolver.step(input_ids)               # 单步
        stats = evolver.evolve(dataloader, n_steps)  # 多步

    Args:
        model: LambdaTransformer（需挂载 metric_predictor 的层）
        lr: 演化优化器的学习率
        reg_coeff: 度量偏移的正则化系数（g 不能偏离 1 太远）
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        reg_coeff: float = 0.01,
    ):
        self.model = model
        self.reg_coeff = reg_coeff

        # 收集所有 metric_predictor 的可训练参数
        self._metric_params = self._collect_metric_params(model)
        if not self._metric_params:
            raise ValueError("No metric_predictor found in model. "
                             "Ensure model has lambda_scale > 0.")

        self.optimizer = torch.optim.Adam(self._metric_params, lr=lr)

        # 统计
        self.curvature_history: List[float] = []
        self.loss_history: List[float] = []

    def _collect_metric_params(self, model: nn.Module) -> List[nn.Parameter]:
        """收集所有 metric_predictor 的参数。"""
        params = []
        for name, module in model.named_modules():
            if hasattr(module, "metric_predictor") and module.metric_predictor is not None:
                for p in module.metric_predictor.parameters():
                    if p.requires_grad:
                        params.append(p)
        return params

    def _compute_ricci_flow_loss(
        self,
        g_diags: List[torch.Tensor],
    ) -> torch.Tensor:
        """计算 Ricci 流损失 = 标量曲率的 L2 模 + 度量偏移正则项。

        目标：minimize ||R||² + λ · ||g-1||²
        即找到使流形尽可能"平坦"的度量预测器参数。
        """
        from lambda_flow.geometry.curvature import scalar_curvature_diagonal

        curvature_loss = 0.0
        reg_loss = 0.0
        n = len(g_diags)

        for g in g_diags:
            # 标量曲率
            R = scalar_curvature_diagonal(g, lambda_scale=0.01)
            curvature_loss += (R ** 2).mean()

            # 正则：g_diag 不应远离 1
            reg_loss += ((g - 1.0) ** 2).mean()

        return curvature_loss / n + self.reg_coeff * reg_loss / n

    @torch.enable_grad()
    def step(self, input_ids: torch.Tensor) -> Dict[str, float]:
        """单步 Ricci 流演化。

        前向传播收集 g_diags → 计算曲率损失 → 反向传播更新参数。

        Args:
            input_ids: [B, S] token IDs

        Returns:
            统计字典: curvature_loss, reg_loss, total_loss, mean_curvature
        """
        # 冻结非 metric_predictor 的参数
        for p in self.model.parameters():
            p.requires_grad = (p in self._metric_params)

        self.model.train()
        self.optimizer.zero_grad()

        # 前向传播，收集 g_diags
        outputs = self.model(input_ids, return_g_diag=True)
        g_diags_tensor = outputs["g_diags"]  # [L, B, S, D]

        # 转为 list of [B, S, D]
        g_diags_list = [g_diags_tensor[i] for i in range(g_diags_tensor.shape[0])]

        # 计算 Ricci 流损失
        total_loss = self._compute_ricci_flow_loss(g_diags_list)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._metric_params, 1.0)
        self.optimizer.step()

        # 统计
        curvature_val = float(total_loss.item())
        self.curvature_history.append(curvature_val)
        self.loss_history.append(curvature_val)

        # 恢复全部参数可训练（供后续常规训练）
        for p in self.model.parameters():
            p.requires_grad = True

        return {
            "ricci_loss": curvature_val,
            "mean_curvature": curvature_val,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    def evolve(
        self,
        dataloader: Iterator,
        n_steps: int = 100,
        pbar: bool = True,
    ) -> Dict[str, Any]:
        """多步 Ricci 流演化。

        Args:
            dataloader: 提供 {"input_ids": ..., "labels": ...} 的数据迭代器
            n_steps: 总演化步数
            pbar: 是否显示进度条

        Returns:
            统计字典: final_loss, n_steps, curvature_history, loss_history
        """
        data_iter = iter(dataloader)

        iterator = tqdm(range(n_steps), desc="Ricci flow") if pbar else range(n_steps)
        for step in iterator:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            input_ids = batch["input_ids"]
            stats = self.step(input_ids)

            if pbar:
                iterator.set_postfix(loss=f"{stats['ricci_loss']:.6f}")

        return {
            "final_loss": self.loss_history[-1] if self.loss_history else 0.0,
            "n_steps": n_steps,
            "curvature_history": self.curvature_history,
            "loss_history": self.loss_history,
        }


def smooth_metric_predictor(
    model: nn.Module,
    dataloader,
    n_steps: int = 50,
    lr: float = 0.001,
) -> Dict[str, Any]:
    """快捷函数：对模型的度量预测器执行 Ricci 平滑。

    Args:
        model: 挂载了 metric_predictor 的 LambdaTransformer
        dataloader: 数据迭代器
        n_steps: 演化步数
        lr: 优化器学习率

    Returns:
        演化统计
    """
    evolver = RicciFlowEvolver(model, lr=lr)
    return evolver.evolve(dataloader, n_steps)
