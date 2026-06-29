"""LambdaFlow 异方差度量预测模块。

v3: 移除 spectral_norm（每次 forward 的 power iteration 开销 > Linear 本身）。
    训练时由外部梯度裁剪保证稳定性。
"""
import torch
import torch.nn as nn


class HeteroscedasticPredictor(nn.Module):
    """异方差预测器：输出 ``mu`` 和 ``log_var``。

    v3: 去掉 spectral_norm，由训练器的 grad clipping 保证稳定性。
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        log_var_min: float = -5.0,
        log_var_max: float = 3.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.backbone = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_dim),
        )
        self.mu_head = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Linear(dim, dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Linear(dim, dim),
        )
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

    def forward(self, h: torch.Tensor) -> tuple:
        """
        Args:
            h: 输入特征 ``[B, S, D]``。

        Returns:
            (mu, log_var) 元组。
        """
        feat = self.backbone(h)
        mu = self.mu_head(feat)
        log_var = self.logvar_head(feat)
        log_var = torch.clamp(log_var, min=self.log_var_min, max=self.log_var_max)
        return mu, log_var


class DiagonalMetricPredictor(nn.Module):
    """对角度量预测器：输出 ``D`` 维 ``sigma_sq``，构造 ``g_diag = 1 + lambda * sigma_sq``。

    训练时 ``return_mu=True`` 才会计算 mu（省算力）。
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        lambda_scale: float = 0.01,
    ):
        super().__init__()
        self.predictor = HeteroscedasticPredictor(dim, hidden_dim)
        self.lambda_scale = lambda_scale

    def forward(self, h_src: torch.Tensor, return_mu: bool = False) -> tuple:
        """
        Args:
            h_src: 源隐状态 ``[B, S, D]``。
            return_mu: 是否返回 mu（训练时可设为 False 跳过）。

        Returns:
            (g_diag, mu, log_var, sigma_sq) 元组。
            当 return_mu=False 时 mu 为占位 None。
        """
        mu, log_var = self.predictor(h_src)
        sigma_sq = torch.exp(log_var)
        g_diag = 1.0 + self.lambda_scale * sigma_sq
        if not return_mu:
            mu = None
        return g_diag, mu, log_var, sigma_sq
