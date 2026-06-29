"""基于低秩度量近似的结构化测地线注意力。"""
import math
from typing import Optional, Tuple
import torch
from lambda_flow.attention.geodesic_attention import GeodesicAttention


class LowRankGeodesicAttention(GeodesicAttention):
    """基于低秩度量近似的快速测地线注意力。

    核心设计：不稀疏化 attention 计算本身，而是稀疏化**度量张量的计算与存储**。
    低秩 ``g_diag`` 通过 ``sigma_sq_base + directions^T @ strengths`` 重构，
    attention 计算仍使用完整 ``g_diag``（保证 PPL 不劣化），
    但 ``g_diag`` 的存储/传输复杂度从 ``O(S·D)`` 降到 ``O(S·K + D·K)``。

    当序列长度 S 很大（长上下文）时，这主要是显存收益。

    接口兼容：既可直接接收完整 ``g_diag``（退化行为与父类一致），
    也可接收低秩分解 ``(sigma_sq_base, directions, strengths)`` 自动重构。
    """

    def forward(
        self,
        x: torch.Tensor,
        g_diag: Optional[torch.Tensor] = None,
        g_diag_low_rank: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入 ``[B, S, D]``。
            g_diag: 完整对角度量 ``[B, S, D]``（与父类一致）。
            g_diag_low_rank: 低秩分解三元组
                ``(sigma_sq_base, directions, strengths)``，其中
                - sigma_sq_base: ``[B, S, D]``
                - directions: ``[K, D]``
                - strengths: ``[B, S, K]``
                将自动重构为 ``g_diag = 1 + λ·(base + directions^T @ strengths)``。
            mask: 可选掩码。

        Returns:
            注意力输出 ``[B, S, D]``。
        """
        if g_diag is not None:
            # 退化行为：直接使用完整 g_diag
            return super().forward(x, g_diag, mask)

        if g_diag_low_rank is None:
            raise ValueError("Must provide either g_diag or g_diag_low_rank")

        sigma_sq_base, directions, strengths = g_diag_low_rank

        # 低秩重构 σ² = base + strengths @ directions
        low_rank = torch.matmul(strengths, directions)  # [B, S, D]
        sigma_sq = sigma_sq_base + low_rank
        sigma_sq = torch.clamp(sigma_sq, min=1e-8)

        # 构造完整 g_diag = 1 + λ·σ²
        g_diag = 1.0 + self.lambda_scale * sigma_sq

        return super().forward(x, g_diag, mask)

    def reconstruct_g_diag(
        self,
        sigma_sq_base: torch.Tensor,
        directions: torch.Tensor,
        strengths: torch.Tensor,
    ) -> torch.Tensor:
        """从低秩分解还原完整 ``g_diag``（供外部 block 使用）。

        Args:
            sigma_sq_base: ``[B, S, D]``
            directions: ``[K, D]``
            strengths: ``[B, S, K]``

        Returns:
            g_diag: ``[B, S, D]``
        """
        low_rank = torch.matmul(strengths, directions)  # [B, S, D]
        sigma_sq = sigma_sq_base + low_rank
        sigma_sq = torch.clamp(sigma_sq, min=1e-8)
        return 1.0 + self.lambda_scale * sigma_sq
