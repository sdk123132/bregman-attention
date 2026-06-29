# bregman_attn/psi.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvexPotential(nn.Module):
    """
    psi(x) = 0.5 * ||x||^2 + sum_i softplus(w_i^T x + b_i)

    严格凸，C^2，Hessian eigenvalue >= 1。
    """
    def __init__(self, dim: int, num_units: int = 256, init_scale: float = 0.01):
        super().__init__()
        self.dim = dim
        self.num_units = num_units
        # 小初始化：训练初期 psi ≈ 0.5 * ||x||^2，行为接近欧氏
        self.W = nn.Parameter(torch.randn(num_units, dim) * init_scale)
        self.b = nn.Parameter(torch.zeros(num_units))

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim] -> [...]
        z = F.linear(x, self.W, self.b)            # [..., num_units]
        return 0.5 * x.pow(2).sum(dim=-1) + F.softplus(z).sum(dim=-1)

    def grad_psi(self, x: torch.Tensor) -> torch.Tensor:
        # 手写梯度，避免高阶 autograd
        z = F.linear(x, self.W, self.b)            # [..., num_units]
        sig = torch.sigmoid(z)                     # [..., num_units]
        return x + torch.einsum('...m,md->...d', sig, self.W)

    def bregman(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        D_psi(x || y) = psi(x) - psi(y) - <grad psi(y), x - y>
        x, y: [..., dim], broadcastable.
        return: [...]
        """
        psi_x = self.psi(x)
        psi_y = self.psi(y)
        gy = self.grad_psi(y)
        cross = (gy * (x - y)).sum(dim=-1)
        return psi_x - psi_y - cross

    def hess_trace(self, x: torch.Tensor) -> torch.Tensor:
        """trace(∇²ψ(x)) - d。"""
        z = F.linear(x, self.W, self.b)  # [..., num_units]
        sig = torch.sigmoid(z)
        sig_prime = sig * (1 - sig)       # [..., num_units]
        w_norm_sq = (self.W ** 2).sum(dim=-1)  # [num_units]
        return (sig_prime * w_norm_sq).sum(dim=-1)  # [...]
