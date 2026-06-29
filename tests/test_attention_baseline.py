"""tests/test_attention_baseline.py

Gate G0: psi.W=0 时 BregmanAttention 退化为手写 baseline，误差 < 1e-5。
"""
import math
import torch
from bregman_attn.attention import BregmanAttention


def hand_baseline(q, k, v, causal_mask, temperature, attention_mask=None):
    """
    手写 softmax(QK^T/√d - ||K||^2/(2√d)) baseline。
    q, k, v: [B, H, S, dh]
    causal_mask: [1, 1, S, S] bool, True 表示 mask 掉
    """
    cross = torch.matmul(q, k.transpose(-2, -1))  # [B, H, S, S]
    k_sq = (k * k).sum(dim=-1, keepdim=True)      # [B, H, S, 1]
    scores = (cross - 0.5 * k_sq.transpose(-2, -1)) / temperature
    scores = scores.masked_fill(causal_mask, float("-inf"))
    if attention_mask is not None:
        scores = scores + attention_mask
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    return out


def test_baseline_equivalence():
    B, S, D, H = 2, 16, 64, 4
    dh = D // H
    x = torch.randn(B, S, D)
    attention_mask = torch.zeros(B, 1, 1, S)

    # 初始化 BregmanAttention
    breg = BregmanAttention(dim=D, num_heads=H, psi_units=256, max_seq_len=1024)
    # 冻结 psi 参数并置零（ψ = ½||·||²）
    with torch.no_grad():
        breg.psi.W.zero_()
        breg.psi.b.zero_()
    breg.psi.W.requires_grad_(False)
    breg.psi.b.requires_grad_(False)

    breg.eval()
    with torch.no_grad():
        out_breg, _ = breg(x, attention_mask=attention_mask)

    # 手动复现 Q/K/V 投影和 baseline 计算
    qkv = breg.c_attn(x)
    q, k, v = qkv.split(D, dim=-1)
    q = q.view(B, S, H, dh).transpose(1, 2)
    k = k.view(B, S, H, dh).transpose(1, 2)
    v = v.view(B, S, H, dh).transpose(1, 2)

    causal = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    causal_mask = causal.unsqueeze(0).unsqueeze(0)

    out_base = hand_baseline(q, k, v, causal_mask, breg.temperature, attention_mask)
    out_base = out_base.transpose(1, 2).contiguous().view(B, S, D)
    out_base = breg.c_proj(out_base)

    diff = (out_breg - out_base).abs().max()
    assert diff < 1e-5, f"Baseline equivalence failed: max diff = {diff.item()}"
    print(f"✓ Gate G0: max diff = {diff.item():.2e} (< 1e-5)")


if __name__ == "__main__":
    test_baseline_equivalence()
    print("\nGate G0 passed.")
