"""tests/test_psi.py

Bregman psi 的 4 项单元测试（S0 通过判据）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from bregman_attn.psi import ConvexPotential


def test_bregman_self_zero():
    """1. D_psi(x, x) == 0（容忍 1e-5）。"""
    psi = ConvexPotential(dim=64, num_units=256)
    x = torch.randn(8, 64)
    d = psi.bregman(x, x)
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-5)


def test_bregman_nonnegative():
    """2. D_psi(x, y) >= -1e-5 在 1000 个随机 (x,y) 上。"""
    psi = ConvexPotential(dim=64, num_units=256)
    for _ in range(1000):
        x = torch.randn(64)
        y = torch.randn(64)
        d = psi.bregman(x, y)
        assert d.item() >= -1e-5, f"D_psi(x,y) = {d.item()} < -1e-5"


def test_zero_units_recover_euclidean():
    """3. 当 num_units = 0 时，D_psi(x,y) ≈ 0.5*||x-y||^2。"""
    # 构造特殊 init：num_units = 0，此时 psi(x) = 0.5*||x||^2
    psi = ConvexPotential(dim=64, num_units=0)
    # 手动把 W/b 设为空，避免未初始化参数问题
    psi.W = nn.Parameter(torch.empty(0, 64))
    psi.b = nn.Parameter(torch.empty(0))

    x = torch.randn(8, 64)
    y = torch.randn(8, 64)
    d = psi.bregman(x, y)
    d_target = 0.5 * (x - y).pow(2).sum(dim=-1)
    assert torch.allclose(d, d_target, atol=1e-5)


def test_hessian_numerical():
    """4. Hessian 数值验证：解析 vs autograd 误差 < 1e-4。"""
    psi = ConvexPotential(dim=16, num_units=64)
    x = torch.randn(16)

    # 解析 Hessian
    z = F.linear(x, psi.W, psi.b)
    sig = torch.sigmoid(z)
    sig_prime = sig * (1 - sig)
    # H = I + sum_i sig_prime_i * w_i w_i^T
    H_analytic = torch.eye(16)
    for i in range(psi.num_units):
        H_analytic += sig_prime[i].item() * torch.outer(psi.W[i], psi.W[i])

    # 数值 Hessian
    def psi_scalar(x_):
        return psi.psi(x_).sum()

    H_numeric = torch.autograd.functional.hessian(psi_scalar, x)
    error = (H_analytic - H_numeric).abs().max()
    assert error < 1e-4, f"Hessian max error = {error.item()}"


if __name__ == "__main__":
    test_bregman_self_zero()
    print("✓ test_bregman_self_zero")
    test_bregman_nonnegative()
    print("✓ test_bregman_nonnegative")
    test_zero_units_recover_euclidean()
    print("✓ test_zero_units_recover_euclidean")
    test_hessian_numerical()
    print("✓ test_hessian_numerical")
    print("\nAll 4 tests passed.")
