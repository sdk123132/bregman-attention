# bregman_attn/model.py
import torch
from transformers import GPT2LMHeadModel
from .attention import BregmanAttention


def patch_gpt2_with_bregman(
    model: GPT2LMHeadModel,
    psi_units: int = 256,
    freeze_proj: bool = True,
) -> GPT2LMHeadModel:
    cfg = model.config
    for block in model.transformer.h:
        old = block.attn
        new = BregmanAttention(
            dim=cfg.n_embd,
            num_heads=cfg.n_head,
            psi_units=psi_units,
            max_seq_len=cfg.n_positions,
        ).to(next(old.parameters()).device, dtype=next(old.parameters()).dtype)
        with torch.no_grad():
            new.c_attn.weight.copy_(old.c_attn.weight)
            new.c_attn.bias.copy_(old.c_attn.bias)
            new.c_proj.weight.copy_(old.c_proj.weight)
            new.c_proj.bias.copy_(old.c_proj.bias)
        if freeze_proj:
            new.c_attn.weight.requires_grad_(False)
            new.c_attn.bias.requires_grad_(False)
            new.c_proj.weight.requires_grad_(False)
            new.c_proj.bias.requires_grad_(False)
        block.attn = new
    # 冻结 backbone 的所有非 psi 参数
    for n, p in model.named_parameters():
        if "psi" not in n:
            p.requires_grad_(False)
    return model
