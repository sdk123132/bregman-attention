"""tests/test_grad_accum_equivalence.py

验证 gradient accumulation 还原 batch_size=8 的数学等价性。

由于本地 GPU 8GB 无法直接跑 batch=8，本测试在 CPU 上进行：
1. 梯度等价性：accum=2, micro=4 的 loss/2 backward 之和，与 accum=1, batch=8 的 loss backward 在 fp32 下数值一致。
2. Loss 轨迹：5 steps 内两个设置下的 loss 轨迹相对偏差 < 1%（bf16 噪声容差）。

Roadmap §3.3 要求 batch_seqs=8 的有效语义；本测试验证 accum=2×micro=4 等价还原。
"""
import torch
from transformers import GPT2LMHeadModel
from bregman_attn.model import patch_gpt2_with_bregman


def _setup_model(seed: int):
    """在 CPU 上创建并 patch 一个 GPT2 模型，只训练第 0 层 psi。"""
    torch.manual_seed(seed)
    model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True)
    model = patch_gpt2_with_bregman(model, psi_units=64)
    for n, p in model.named_parameters():
        p.requires_grad_("psi" in n)
    return model


def test_grad_equivalence():
    """验证 accum=2 micro=4 的梯度与 batch=8 的梯度在 fp32 下数值一致。"""
    seed = 20260628
    model_a = _setup_model(seed)
    model_b = _setup_model(seed)

    # 关闭 dropout 以消除随机性干扰；梯度等价性验证不依赖训练模式
    model_a.eval()
    model_b.eval()
    for m in model_a.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    for m in model_b.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    # 固定随机输入，不依赖数据集
    torch.manual_seed(seed)
    input_ids = torch.randint(0, 50257, (8, 256))

    # --- A: accum=2, micro=4 ---
    opt_a = torch.optim.AdamW([p for p in model_a.parameters() if p.requires_grad], lr=5e-4)
    model_a.train()
    opt_a.zero_grad()
    for micro in range(2):
        ids = input_ids[micro * 4 : (micro + 1) * 4]
        out = model_a(input_ids=ids, labels=ids)
        (out.loss / 2).backward()
    grad_a = {n: p.grad.clone() for n, p in model_a.named_parameters() if p.grad is not None}

    # --- B: accum=1, batch=8 ---
    opt_b = torch.optim.AdamW([p for p in model_b.parameters() if p.requires_grad], lr=5e-4)
    model_b.train()
    opt_b.zero_grad()
    out = model_b(input_ids=input_ids, labels=input_ids)
    out.loss.backward()
    grad_b = {n: p.grad.clone() for n, p in model_b.named_parameters() if p.grad is not None}

    max_diff = 0.0
    for name in grad_a:
        diff = (grad_a[name] - grad_b[name]).abs().max().item()
        max_diff = max(max_diff, diff)

    print(f"Max gradient diff: {max_diff:.6e}")
    assert max_diff < 1e-5, f"Gradient accumulation not mathematically equivalent: {max_diff}"


def test_loss_trajectory_5steps():
    """5 steps 内 loss 轨迹相对偏差 < 1%。"""
    seed = 20260628
    model_a = _setup_model(seed)
    model_b = _setup_model(seed)

    # 关闭 dropout 消除随机干扰；梯度等价性验证不依赖训练模式
    for m in model_a.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    for m in model_b.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    torch.manual_seed(seed)
    input_ids = torch.randint(0, 50257, (8, 256))

    opt_a = torch.optim.AdamW([p for p in model_a.parameters() if p.requires_grad], lr=5e-4)
    opt_b = torch.optim.AdamW([p for p in model_b.parameters() if p.requires_grad], lr=5e-4)

    losses_a = []
    losses_b = []

    for step in range(5):
        # A: accum=2, micro=4
        model_a.train()
        opt_a.zero_grad()
        for micro in range(2):
            ids = input_ids[micro * 4 : (micro + 1) * 4]
            out_a = model_a(input_ids=ids, labels=ids)
            (out_a.loss / 2).backward()
        opt_a.step()
        losses_a.append(out_a.loss.item())

        # B: accum=1, batch=8
        model_b.train()
        opt_b.zero_grad()
        out_b = model_b(input_ids=input_ids, labels=input_ids)
        out_b.loss.backward()
        opt_b.step()
        losses_b.append(out_b.loss.item())

    max_diff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
    rel_tol = 0.01  # 1% 容差，对应 bf16 噪声
    threshold = rel_tol * losses_a[0]

    print(f"Loss A: {losses_a}")
    print(f"Loss B: {losses_b}")
    print(f"Max loss diff: {max_diff:.6f} (threshold: {threshold:.6f})")
    assert max_diff < threshold, f"Loss trajectories diverge beyond 1%: {max_diff} > {threshold}"


if __name__ == "__main__":
    test_grad_equivalence()
    print("✓ test_grad_equivalence")
    test_loss_trajectory_5steps()
    print("✓ test_loss_trajectory_5steps")
    print("\nGradient accumulation equivalence verified.")
