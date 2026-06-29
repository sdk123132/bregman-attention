"""LambdaFlow 低秩异方差度量预测模块。

v3: 移除 spectral_norm。
"""

import torch
import torch.nn as nn


class LowRankHeteroscedasticPredictor(nn.Module):
    """低秩异方差预测器：将 D 维 σ² 分解为 base + K 个主方向。

    严格遵循加法低秩分解公式：
        σ² = σ²_base + Σ_k v_k · s_k
        = σ²_base + directions^T @ strengths

    其中 ``directions`` 是跨 batch 共享的 D 维主方向，
    ``strengths`` 是每 token 在每个主方向上的非负强度。

    Args:
        dim: 隐藏维度 D
        rank: 低秩 K（K << D）
        hidden_dim: 预测器 backbone 的 hidden 维度
        log_var_min: log_var 下界（clamp 用）
        log_var_max: log_var 上界（clamp 用）
    """

    def __init__(
        self,
        dim: int,
        rank: int = 16,
        hidden_dim: int = None,
        log_var_min: float = -5.0,
        log_var_max: float = 3.0,
    ):
        super().__init__()
        self.dim = dim
        self.rank = rank
        hidden_dim = hidden_dim or dim
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

        # 共享 backbone
        self.backbone = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_dim),
        )

        # μ 预测头
        self.mu_head = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Linear(dim, dim),
        )

        # 基础 log_var → σ²_base（对角，逐维独立）
        self.logvar_base_head = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Linear(dim, dim),
        )

        # 共享主方向 [K, D] —— 跨 batch 共享，可学习
        self.directions = nn.Parameter(torch.randn(rank, dim) * 0.02)

        # 每 token 主方向强度预测头 → [B, S, K]
        self.strength_head = nn.Sequential(
            nn.Linear(hidden_dim, rank),
            nn.Linear(rank, rank),
        )

    def forward(self, h: torch.Tensor) -> tuple:
        """前向传播。

        Args:
            h: 输入特征 ``[B, S, D]``

        Returns:
            (mu, log_var, sigma_sq_base, directions, strengths)
        """
        feat = self.backbone(h)
        mu = self.mu_head(feat)

        # 基础 log_var → σ²_base
        log_var_base = self.logvar_base_head(feat)
        log_var_base = torch.clamp(log_var_base, min=self.log_var_min, max=self.log_var_max)
        sigma_sq_base = torch.exp(log_var_base)

        # 低秩强度（softplus 确保非负）
        strengths_raw = self.strength_head(feat)
        strengths = torch.nn.functional.softplus(strengths_raw)

        # 低秩项：strengths @ directions → [B, S, D]
        #   directions: [K, D]   strengths: [B, S, K]
        #   strengths @ directions = [B, S, K] @ [K, D] = [B, S, D]
        sigma_sq_low_rank = torch.matmul(strengths, self.directions)

        # 完整 σ²（加法低秩，数值截断到正域）
        sigma_sq = sigma_sq_base + sigma_sq_low_rank
        sigma_sq = torch.clamp(sigma_sq, min=1e-8)

        # 还原 log_var 以兼容现有 OOD 检测代码
        log_var = torch.log(sigma_sq)
        log_var = torch.clamp(log_var, min=self.log_var_min, max=self.log_var_max)

        return mu, log_var, sigma_sq_base, self.directions, strengths

    def to_dense(self, sigma_sq_base: torch.Tensor, directions: torch.Tensor,
                 strengths: torch.Tensor, lambda_scale: float = 0.01) -> torch.Tensor:
        """将低秩分解还原为完整 ``g_diag``。"""
        low_rank = torch.matmul(strengths, directions)
        sigma_sq = sigma_sq_base + low_rank
        sigma_sq = torch.clamp(sigma_sq, min=1e-8)
        return 1.0 + lambda_scale * sigma_sq
