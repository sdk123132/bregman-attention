# bregman_attn/data.py
"""数据加载 — 与 Λ-Flow 论文 §9.1 对齐，确保可对账。"""
import random
import torch
from datasets import load_dataset, Dataset
from transformers import GPT2TokenizerFast

# Wikitext-2 cache path (avoids network timeout in offline environments)
_WIKITEXT2_CACHE = r"C:\Users\MR\.cache\huggingface\datasets\wikitext\wikitext-2-raw-v1\0.0.0\b08601e04326c79dfdd32d625aee71d232d685c3"


def _load_wikitext2(split: str):
    """Load wikitext-2 split directly from cached arrow file (no network check)."""
    import os
    arrow_file = os.path.join(_WIKITEXT2_CACHE, f"wikitext-{split}.arrow")
    try:
        return Dataset.from_file(arrow_file)
    except Exception:
        # Fallback to load_dataset if cache is missing
        return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)


def wikitext2_loader(tok: GPT2TokenizerFast, split: str = "train", batch_seqs: int = 8,
                     seq_len: int = 1024, infinite: bool = False):
    """WikiText-2-raw-v1 数据加载器。"""
    ds = _load_wikitext2(split)
    # 合并所有文本
    text = "\n\n".join([item["text"] for item in ds if item["text"].strip()])
    tokens = tok.encode(text, return_tensors="pt").squeeze(0)

    # 切成 seq_len 的块
    n = tokens.numel()
    if n < seq_len:
        raise ValueError(f"Dataset too short: {n} tokens < {seq_len}")

    idx = 0
    while True:
        if idx + batch_seqs * seq_len > n:
            if infinite:
                idx = 0
                continue
            else:
                break
        batch = tokens[idx: idx + batch_seqs * seq_len].view(batch_seqs, seq_len)
        idx += batch_seqs * seq_len
        yield {"input_ids": batch}


def wikitext2_ppl_loader(tok: GPT2TokenizerFast, split: str = "test",
                         max_length: int = 1024, stride: int = 512):
    """滑动窗口 PPL 评测加载器。"""
    ds = _load_wikitext2(split)
    text = "\n\n".join([item["text"] for item in ds if item["text"].strip()])
    tokens = tok.encode(text, return_tensors="pt").squeeze(0)

    n = tokens.numel()
    starts = list(range(0, n, stride))
    for start in starts:
        end = min(start + max_length, n)
        if end - start < 2:
            continue
        yield {
            "input_ids": tokens[start:end].unsqueeze(0),
            "seq_len": end - start,
            "start": start,
            "end": end,
        }


def _fixed_split(indices, seed=20260628):
    """50/50 固定切分。"""
    rng = random.Random(seed)
    shuffled = indices[:]
    rng.shuffle(shuffled)
    mid = len(shuffled) // 2
    return shuffled[:mid], shuffled[mid:]


def load_ood_data(task: str, tok: GPT2TokenizerFast, max_samples: int = 1000):
    """
    加载 OOD 数据。

    task:
        "gsm8k"    -> GSM8K test 前 1000 题
        "code"     -> code_search_net Python test 前 1000 个函数
        "halu"     -> HaluEval qa split 前 1000 对 (real, hallucinated)

    返回:
        (ood_dev_ids, ood_test_ids), texts, labels
        label=1 表示 OOD, label=0 表示 ID。
    """
    if task == "gsm8k":
        ds = load_dataset("gsm8k", "main", split="test")
        texts = []
        for i, item in enumerate(ds):
            if i >= max_samples:
                break
            texts.append(item["question"] + " " + item["answer"])
        labels = [1] * len(texts)  # 全部视为 OOD

    elif task == "code":
        ds = load_dataset("code_search_net", "python", split="test")
        texts = []
        for i, item in enumerate(ds):
            if i >= max_samples:
                break
            doc = item.get("func_documentation_string", item.get("func_documentation", "")) or ""
            code = item.get("func_code_string", item.get("func_code", "")) or ""
            texts.append(doc + "\n" + code)
        labels = [1] * len(texts)

    elif task == "halu":
        try:
            ds = load_dataset("HaluEval", "qa_samples", split="test")
        except Exception:
            # 离线回退：直接加载缓存 arrow 文件
            from datasets import Dataset
            arrow_path = r"C:/Users/MR/.cache/huggingface/datasets/pminervini___halu_eval/qa_samples/0.0.0/12a856119f03975a94509091e8cada3e6be6ead7/halu_eval-data.arrow"
            ds = Dataset.from_file(arrow_path)
        texts = []
        labels = []
        for i, item in enumerate(ds):
            if i >= max_samples:
                break
            # 字段名: hallucination (yes/no), 不是 hallucinated (bool)
            is_hallucinated = str(item.get("hallucination", "")).lower() == "yes"
            texts.append(item["question"] + " " + item["answer"])
            labels.append(1 if is_hallucinated else 0)
    else:
        raise ValueError(f"Unknown OOD task: {task}")

    indices = list(range(len(texts)))
    dev_ids, test_ids = _fixed_split(indices, seed=20260628)
    return (dev_ids, test_ids), texts, labels


def tokenize_ood_texts(tok: GPT2TokenizerFast, texts, max_len: int = 1024):
    """对 OOD 文本做 tokenization。"""
    tok.pad_token = tok.eos_token
    out = tok(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
    )
    return out["input_ids"]


# --- 数据 hash 校验（反作弊 §8.1） ---

def hash_split(texts, labels):
    """对 split 算 SHA-256 指纹。"""
    import hashlib, json
    payload = json.dumps({"texts": texts, "labels": labels}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_data_hashes(tok, out_path: str = "report/data_hashes.json"):
    """预计算所有 split 的 hash 并保存。"""
    import json, os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    hashes = {}
    # WikiText-2
    for split in ["train", "validation", "test"]:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        texts = [item["text"] for item in ds]
        h = hash_split(texts, [0] * len(texts))
        hashes[f"wikitext2_{split}"] = h

    for task in ["gsm8k", "code", "halu"]:
        (_, test_ids), texts, labels = load_ood_data(task, tok)
        h = hash_split([texts[i] for i in test_ids], [labels[i] for i in test_ids])
        hashes[f"{task}_test"] = h
        dev_ids, _ = _fixed_split(list(range(len(texts))), seed=20260628)
        h_dev = hash_split([texts[i] for i in dev_ids], [labels[i] for i in dev_ids])
        hashes[f"{task}_dev"] = h_dev

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2, ensure_ascii=False)
