# bregman_attn/baselines/softmax_entropy.py
"""Softmax 熵 OOD 基线。"""
import torch
import torch.nn.functional as F


def extract_scores(model, input_ids):
    """最后一层 next-token softmax 熵的 token mean。"""
    model.eval()
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # [B, S, V]
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)  # [B, S]
    return entropy.mean(dim=-1).cpu()
