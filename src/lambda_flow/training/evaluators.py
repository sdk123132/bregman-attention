"""LambdaFlow 评估函数集合。"""
import math
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def evaluate_perplexity(model, dataloader: DataLoader, device: str) -> tuple:
    """计算验证集 PPL。

    与 MVP 版本保持完全一致的逻辑：累积 loss * n_valid，再除以总 token 数。
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in tqdm(dataloader, desc="Eval"):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids, labels=labels)
        loss = outputs["loss"]

        n_valid = (labels != 0).sum().item()

        total_loss += loss.item() * n_valid
        total_tokens += n_valid

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(avg_loss)
    return ppl, avg_loss


def evaluate_perplexity_by_frequency(
    model,
    dataloader: DataLoader,
    tokenizer,
    device: str,
    train_word_counts: Optional[Dict[int, int]] = None,
) -> tuple:
    """按训练集频率分箱评估 PPL。

    修正 v0.5：只统计训练集中出现 >=5 次的 token。
    分箱（基于训练集频率）：
      - HighFreq: >100 次
      - MidFreq: 20-100 次
      - LowFreq: 5-20 次
      - UltraRare: <5 次（不统计）
    """
    model.eval()

    # 1. 使用提供的训练集词频，或回退到验证集词频
    if train_word_counts is None:
        word_counts: Dict[int, int] = {}
        for batch in dataloader:
            labels = batch["labels"].to(device)
            for tok in labels.view(-1):
                tok_id = tok.item()
                if tok_id > 0:
                    word_counts[tok_id] = word_counts.get(tok_id, 0) + 1
    else:
        word_counts = train_word_counts

    # 2. 只保留训练集中出现 >=5 次的 token（可学区间）
    eligible_tokens = {
        tok_id: count for tok_id, count in word_counts.items() if count >= 5
    }

    # 3. 按训练集频率排序（高频 → 低频）
    sorted_tokens = sorted(eligible_tokens.items(), key=lambda x: x[1], reverse=True)
    total_eligible = len(sorted_tokens)

    # 4. 分箱
    token_to_bin = {}
    for tok_id, count in eligible_tokens.items():
        if count > 100:
            token_to_bin[tok_id] = 2  # HighFreq
        elif count > 20:
            token_to_bin[tok_id] = 1  # MidFreq
        else:
            token_to_bin[tok_id] = 0  # LowFreq

    # 5. 累积各箱的 loss 和 count
    bin_losses = [0.0, 0.0, 0.0]  # [LowFreq, MidFreq, HighFreq]
    bin_counts = [0, 0, 0]

    for batch in tqdm(dataloader, desc="Freq-Eval"):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids, labels=labels)
        logits = outputs["logits"]

        B, S, V = logits.shape
        flat_logits = logits.view(-1, V)
        flat_labels = labels.view(-1)

        losses = F.cross_entropy(flat_logits, flat_labels, reduction="none")

        # 只处理可学区间的 token
        for tok_id in token_to_bin.keys():
            mask = flat_labels == tok_id
            if mask.sum() > 0:
                bin_idx = token_to_bin[tok_id]
                bin_losses[bin_idx] += losses[mask].sum().item()
                bin_counts[bin_idx] += mask.sum().item()

    # 6. 计算 PPL
    bin_ppls = [math.exp(bin_losses[i] / max(bin_counts[i], 1)) for i in range(3)]

    low_count = sum(1 for c in eligible_tokens.values() if 5 <= c <= 20)
    mid_count = sum(1 for c in eligible_tokens.values() if 20 < c <= 100)
    high_count = sum(1 for c in eligible_tokens.values() if c > 100)

    bin_names = [
        f"LowFreq (5-20, n={low_count} types)",
        f"MidFreq (20-100, n={mid_count} types)",
        f"HighFreq (>100, n={high_count} types)",
    ]

    return bin_ppls, bin_counts, bin_names, total_eligible


@torch.no_grad()
def evaluate_baseline_gpt2(dataloader: DataLoader, device: str) -> tuple:
    """与 Lambda 模型相同的 loss 计算方式评估标准 GPT-2。"""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in tqdm(dataloader, desc="Baseline Eval"):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids)
        logits = outputs.logits
        # labels 已是 next-token（数据集已偏移），直接对齐
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
        )

        n_valid = (labels != 0).sum().item()
        total_loss += loss.item() * n_valid
        total_tokens += n_valid

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(avg_loss)
    return ppl, avg_loss
