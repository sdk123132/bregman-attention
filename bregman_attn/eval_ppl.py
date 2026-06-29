# bregman_attn/eval_ppl.py
"""对 WikiText-2 test 用滑动窗口 1024，stride 512，标准 perplexity 计算。"""
import math
import torch
from .data import wikitext2_ppl_loader


def evaluate_ppl(model, tok, split: str = "test"):
    """对 WikiText-2 test 用滑动窗口 1024，stride 512，标准 perplexity 计算。"""
    from .data import wikitext2_ppl_loader
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    device = next(model.parameters()).device

    loader = wikitext2_ppl_loader(tok, split=split, max_length=1024, stride=512)
    prev_end = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            end = batch["end"]
            # 只计算新出现的 token 的 loss（标准滑动窗口 PPL 协议）
            trg_len = end - prev_end
            if trg_len <= 0:
                continue
            # 构造 labels：前段设为 -100（ignore_index），只计算新 token
            labels = input_ids.clone()
            labels[:, :-trg_len] = -100
            outputs = model(input_ids, labels=labels)
            # HF 返回的是平均 loss（只统计非 -100 的 token）
            loss = outputs.loss * trg_len
            total_loss += loss.item()
            total_tokens += trg_len
            prev_end = end

    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    return ppl


if __name__ == "__main__":
    import argparse, os, yaml
    from transformers import GPT2TokenizerFast, GPT2LMHeadModel
    from .model import patch_gpt2_with_bregman

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda()
    model = patch_gpt2_with_bregman(model, psi_units=cfg.get("psi_units", 256))
    ckpt = cfg.get("ckpt", "checkpoints/bregman_gpt2.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cuda"), strict=False)
    ppl = evaluate_ppl(model, tok, split=args.split)
    print(f"PPL ({args.split}): {ppl:.4f}")
