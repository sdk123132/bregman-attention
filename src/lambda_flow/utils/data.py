"""LambdaFlow 数据加载工具。"""
import torch
from torch.utils.data import Dataset
from datasets import load_dataset


class WikiText2Dataset(Dataset):
    """WikiText-2 数据集封装，与 MVP 版本保持逻辑一致。

    将文本 tokenize 后切分为固定长度块，每块前 ``max_length`` 个 token 为
    ``input_ids``，后 ``max_length`` 个 token 为 ``labels``（已偏移一位）。
    """

    def __init__(self, tokenizer, max_length: int = 256, split: str = "train"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        raw = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n\n".join([item["text"] for item in raw if item["text"].strip()])
        self.tokens = tokenizer.encode(text, return_tensors="pt")[0]
        print(f"[{split}] Total tokens: {len(self.tokens)}")

    def __len__(self) -> int:
        return max(1, len(self.tokens) // self.max_length - 1)

    def __getitem__(self, idx: int) -> dict:
        start = idx * self.max_length
        end = start + self.max_length + 1
        chunk = self.tokens[start:end]
        if len(chunk) < self.max_length + 1:
            chunk = torch.cat([
                chunk,
                torch.zeros(self.max_length + 1 - len(chunk), dtype=torch.long),
            ])
        input_ids = chunk[:self.max_length]
        labels = chunk[1 : self.max_length + 1]
        return {"input_ids": input_ids, "labels": labels}


class TextDataset(Dataset):
    """将文本列表转为 tokenized dataset，用于 OOD 检测等场景。"""

    def __init__(self, texts, tokenizer, max_length: int = 256):
        self.examples = []
        for text in texts:
            tokens = tokenizer.encode(
                text, add_special_tokens=False, truncation=True, max_length=max_length + 1
            )
            if len(tokens) > 1:
                input_ids = tokens[:max_length]
                if len(input_ids) < max_length:
                    input_ids += [tokenizer.eos_token_id] * (max_length - len(input_ids))
                self.examples.append(input_ids)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": torch.tensor(self.examples[idx], dtype=torch.long)}
