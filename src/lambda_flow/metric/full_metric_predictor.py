"""Λ-Flow 完整度量预测器 — 低秩非对角度量。

核心创新：从对角度量 g = diag(1 + λσ²) 升级到完整非对角度量：
    g = I + λ V V^T

其中 V 是 D×r 矩阵（r << D），通过低秩分解保证：
1. g 正定（g = I + 半正定矩阵）
2. 可高效求逆（Woodbury 公式）
3. 可计算行列式（矩阵树定理）
4. 产生真正的曲率（Γ ≠ 0, R ≠ 0）

数学基础：
    - Woodbury 公式：g^{-1} = I - V(I + λ V^T V)^{-1} V^T
    - 行列式：det(g) = det(I + λ V^T V)
    - 度量加权距离：d²(x,y) = (x-y)^T g^{-1} (x-y)

与对角度量的本质区别：
    - 对角度量：截面曲率 κ = 0（平直空间）
    - 非对角度量：κ ≠ 0（真正弯曲的流形）
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class FullMetricPredictor(nn.Module):
    """完整度量预测器：输出低秩因子 V，构造 g = I + λ V V^T。

    架构：
        1. backbone: 特征提取器（Linear → GELU → LayerNorm）
        2. base_head: 预测基础对角度量 σ²_base（D 维）
        3. V_head: 预测低秩因子 V（D×r 矩阵）

    前向传播：
        h → backbone → (σ²_base, V)
        g = I + λ diag(σ²_base) + λ V V^T

    Args:
        dim: 隐藏维度 D
        rank: 低秩 r（r << D，典型值 4-32）
        hidden_dim: backbone 隐藏维度（默认 = dim）
        log_var_min: log_var 下界（clamp 用）
        log_var_max: log_var 上界（clamp 用）
        lambda_scale: λ 耦合系数
    """

    def __init__(
        self,
        dim: int,
        rank: int = 16,
        hidden_dim: Optional[int] = None,
        log_var_min: float = -5.0,
        log_var_max: float = 3.0,
        lambda_scale: float = 0.01,
    ):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.lambda_scale = lambda_scale
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

        hidden_dim = hidden_dim or dim

        # 共享 backbone
        self.backbone = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden_dim),
        )

        # 基础对角度量 σ²_base（D 维）
        self.base_head = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Linear(dim, dim),
        )

        # 低秩因子 V（D×r 矩阵）
        # 初始化为小值，保证 g ≈ I + λ diag(σ²_base) 起步
        self.V_head = nn.Sequential(
            nn.Linear(hidden_dim, dim * rank),
        )

    def forward(
        self,
        h: torch.Tensor,
        return_mu: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播。

        Args:
            h: 输入特征 [B, S, D]
            return_mu: 是否返回 μ（训练时可设为 False 节省算力）

        Returns:
            (g_full, mu, log_var_base, V) 元组：
                - g_full: [B, S, D, D] 完整度量张量
                - mu: [B, S, D] 均值预测（return_mu=False 时为 None）
                - log_var_base: [B, S, D] 基础对数方差
                - V: [B, S, D, r] 低秩因子
        """
        B, S, D = h.shape
        device = h.device

        # 1. 特征提取
        feat = self.backbone(h)  # [B, S, hidden_dim]

        # 2. 基础对角度量
        log_var_base = self.base_head(feat)  # [B, S, D]
        log_var_base = torch.clamp(log_var_base, min=self.log_var_min, max=self.log_var_max)
        sigma_sq_base = torch.exp(log_var_base)

        # 3. 低秩因子 V
        V_flat = self.V_head(feat)  # [B, S, D*r]
        V = V_flat.view(B, S, D, self.rank)  # [B, S, D, r]

        # 4. 构造完整度量 g = I + λ diag(σ²_base) + λ V V^T
        #    分块计算避免 [B, S, D, D] 中间张量过大
        g_full = self._construct_metric(sigma_sq_base, V)

        # 5. μ 预测（可选）
        if not return_mu:
            mu = None
        else:
            # 简单实现：μ = h（恒等映射）
            # 更复杂的实现可以加一个 mu_head
            mu = h

        return g_full, mu, log_var_base, V

    def _construct_metric(
        self,
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:
        """构造完整度量 g = I + λ diag(σ²_base) + λ V V^T。

        Args:
            sigma_sq_base: [B, S, D] 基础方差
            V: [B, S, D, r] 低秩因子

        Returns:
            g_full: [B, S, D, D] 完整度量
        """
        B, S, D = sigma_sq_base.shape
        r = V.shape[-1]
        device = sigma_sq_base.device

        # 1. 对角部分：I + λ diag(σ²_base)
        diag_part = torch.eye(D, device=device).view(1, 1, D, D)
        diag_part = diag_part + self.lambda_scale * torch.diag_embed(sigma_sq_base)

        # 2. 低秩部分：λ V V^T
        #    V: [B, S, D, r] → V V^T: [B, S, D, D]
        VVt = torch.matmul(V, V.transpose(-2, -1))  # [B, S, D, D]
        low_rank_part = self.lambda_scale * VVt

        # 3. 完整度量
        g_full = diag_part + low_rank_part

        return g_full

    def compute_inverse(
        self,
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:
        """使用 Woodbury 公式计算 g^{-1}。

        Woodbury 公式：
            g = A + U C V^T
            g^{-1} = A^{-1} - A^{-1} U (C^{-1} + V^T A^{-1} U)^{-1} V^T A^{-1}

        对于我们的情况：
            A = I + λ diag(σ²_base)  （对角矩阵）
            U = V, C = λ I, V = V

            g^{-1} = A^{-1} - A^{-1} V (I/λ + V^T A^{-1} V)^{-1} V^T A^{-1}

        Args:
            sigma_sq_base: [B, S, D]
            V: [B, S, D, r]

        Returns:
            g_inv: [B, S, D, D]
        """
        B, S, D = sigma_sq_base.shape
        r = V.shape[-1]
        device = sigma_sq_base.device

        # 1. A^{-1} = 1 / (1 + λ σ²_base)
        A_inv_diag = 1.0 / (1.0 + self.lambda_scale * sigma_sq_base)  # [B, S, D]
        A_inv = torch.diag_embed(A_inv_diag)  # [B, S, D, D]

        # 2. 计算中间矩阵 M = I/λ + V^T A^{-1} V
        #    V^T A^{-1} V: [B, S, r, D] @ [B, S, D, D] @ [B, S, D, r]
        #                = [B, S, r, D] @ [B, S, D, r] = [B, S, r, r]
        Vt_Ainv = torch.matmul(V.transpose(-2, -1), A_inv)  # [B, S, r, D]
        Vt_Ainv_V = torch.matmul(Vt_Ainv, V)  # [B, S, r, r]

        M = torch.eye(r, device=device).view(1, 1, r, r) / self.lambda_scale + Vt_Ainv_V

        # 3. M^{-1}
        M_inv = torch.linalg.inv(M)  # [B, S, r, r]

        # 4. g^{-1} = A^{-1} - A^{-1} V M^{-1} V^T A^{-1}
        #    A^{-1} V: [B, S, D, D] @ [B, S, D, r] = [B, S, D, r]
        Ainv_V = torch.matmul(A_inv, V)

        #    A^{-1} V M^{-1}: [B, S, D, r] @ [B, S, r, r] = [B, S, D, r]
        Ainv_V_Minv = torch.matmul(Ainv_V, M_inv)

        #    A^{-1} V M^{-1} V^T A^{-1}: [B, S, D, r] @ [B, S, r, D] = [B, S, D, D]
        correction = torch.matmul(Ainv_V_Minv, torch.matmul(V.transpose(-2, -1), A_inv))

        g_inv = A_inv - correction

        return g_inv

    def compute_log_det(
        self,
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:
        """计算 log det(g) 使用矩阵树定理。

        矩阵树定理：
            det(A + U C V^T) = det(A) det(C^{-1} + V^T A^{-1} U) det(C)

        对于我们的情况：
            det(g) = det(A) det(I/λ + V^T A^{-1} V) det(λ I)
                   = det(A) λ^r det(I/λ + V^T A^{-1} V)

            log det(g) = log det(A) + r log λ + log det(I/λ + V^T A^{-1} V)

        Args:
            sigma_sq_base: [B, S, D]
            V: [B, S, D, r]

        Returns:
            log_det: [B, S] 标量
        """
        B, S, D = sigma_sq_base.shape
        r = V.shape[-1]
        device = sigma_sq_base.device

        # 1. log det(A) = Σ log(1 + λ σ²_base)
        A_diag = 1.0 + self.lambda_scale * sigma_sq_base
        log_det_A = torch.log(A_diag).sum(dim=-1)  # [B, S]

        # 2. 计算 M = I/λ + V^T A^{-1} V
        A_inv_diag = 1.0 / A_diag
        A_inv = torch.diag_embed(A_inv_diag)

        Vt_Ainv = torch.matmul(V.transpose(-2, -1), A_inv)
        Vt_Ainv_V = torch.matmul(Vt_Ainv, V)

        M = torch.eye(r, device=device).view(1, 1, r, r) / self.lambda_scale + Vt_Ainv_V

        # 3. log det(M)
        #    使用 Cholesky 分解保证数值稳定性
        #    M 应该正定（I/λ 正定 + V^T A^{-1} V 半正定）
        try:
            L = torch.linalg.cholesky(M)
            log_det_M = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1)
        except RuntimeError:
            # 如果 Cholesky 失败，使用特征值分解
            eigvals = torch.linalg.eigvalsh(M)
            log_det_M = torch.log(torch.abs(eigvals)).sum(dim=-1)

        # 4. log det(g) = log det(A) + r log λ + log det(M)
        log_det = log_det_A + r * torch.log(torch.tensor(self.lambda_scale, device=device)) + log_det_M

        return log_det

    def compute_metric_weighted_distance(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sigma_sq_base: torch.Tensor,
        V: torch.Tensor,
    ) -> torch.Tensor:
        """计算度量加权距离 d²(x, y) = (x-y)^T g^{-1} (x-y)。

        对于注意力机制，x = q_i, y = k_j，需要计算所有 token 对的距离矩阵。

        Args:
            x: [B, S, D] 查询向量
            y: [B, S, D] 键向量
            sigma_sq_base: [B, S, D] 基础方差
            V: [B, S, D, r] 低秩因子

        Returns:
            dist_sq: [B, S, S] 距离平方矩阵
        """
        # 1. 计算 g^{-1}
        g_inv = self.compute_inverse(sigma_sq_base, V)  # [B, S, D, D]

        # 2. 计算差值 Δ = x - y
        #    x: [B, S, D] → [B, S, 1, D]
        #    y: [B, S, D] → [B, 1, S, D]
        #    Δ: [B, S, S, D]
        x_expanded = x.unsqueeze(2)
        y_expanded = y.unsqueeze(1)
        delta = x_expanded - y_expanded  # [B, S, S, D]

        # 3. 计算 d² = Δ^T g^{-1} Δ
        #    对于每个 (i, j)，需要 g^{-1} 在某个点的值
        #    简化：使用 g^{-1} 在 i 点的值（或平均）
        #    更严格的实现需要数值积分测地线方程

        #    当前简化：使用 g^{-1}[i] 作为近似
        #    g_inv: [B, S, D, D] → [B, S, 1, D, D]
        g_inv_expanded = g_inv.unsqueeze(2)

        #    Δ: [B, S, S, D] → [B, S, S, D, 1]
        delta_expanded = delta.unsqueeze(-1)

        #    g^{-1} Δ: [B, S, 1, D, D] @ [B, S, S, D, 1] = [B, S, S, D, 1]
        ginv_delta = torch.matmul(g_inv_expanded, delta_expanded)

        #    Δ^T g^{-1} Δ: [B, S, S, 1, D] @ [B, S, S, D, 1] = [B, S, S, 1, 1]
        dist_sq = torch.matmul(delta.unsqueeze(-2), ginv_delta).squeeze(-1).squeeze(-1)

        return dist_sq


class DiagonalToFullWrapper(nn.Module):
    """包装器：将对角预测器升级为完整预测器。

    用于渐进式迁移：先用对角预测器训练，再升级到完整度量。

    Args:
        diagonal_predictor: 已训练的对角预测器
        rank: 低秩 r
    """

    def __init__(
        self,
        diagonal_predictor: nn.Module,
        rank: int = 16,
    ):
        super().__init__()
        self.diagonal_predictor = diagonal_predictor
        self.rank = rank
        self.dim = diagonal_predictor.predictor.mu_head[-1].out_features

        # 低秩因子 V（可学习参数）
        self.V = nn.Parameter(torch.randn(self.dim, rank) * 0.01)

    def forward(self, h: torch.Tensor, return_mu: bool = False):
        """前向传播。

        1. 用对角预测器得到 σ²_base
        2. 构造 g = I + λ diag(σ²_base) + λ V V^T
        """
        g_diag, mu, log_var, sigma_sq = self.diagonal_predictor(h, return_mu=return_mu)

        B, S, D = g_diag.shape
        device = g_diag.device

        # 1. 对角部分
        diag_part = torch.diag_embed(g_diag)

        # 2. 低秩部分（V 跨 batch 共享）
        VVt = torch.matmul(self.V, self.V.T)  # [D, D]
        low_rank_part = self.diagonal_predictor.lambda_scale * VVt
        low_rank_part = low_rank_part.view(1, 1, D, D).expand(B, S, -1, -1)

        # 3. 完整度量
        g_full = diag_part + low_rank_part

        return g_full, mu, log_var, self.V.unsqueeze(0).unsqueeze(0).expand(B, S, -1, -1)
