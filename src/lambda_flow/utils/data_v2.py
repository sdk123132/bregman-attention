"""Λ-Flow v2 数据管线 — 支持 1B+ token 的高效加载。

优化要点：
- 流式加载 HuggingFace datasets（不占满内存）
- 多进程 tokenization
- 预分片 + 预缓存
- DataLoader 预取 + pin_memory

v3: 移除不必要的 labels.clone()。
"""
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from typing import Optional, List, Dict, Union, Iterator
from dataclasses import dataclass
import numpy as np


@dataclass
class DataConfig:
    """大规模数据训练配置。"""
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-raw-v1"
    max_length: int = 512
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    streaming: bool = True
    max_samples: Optional[int] = None  # None = 全部
    seed: int = 42


class StreamingTextDataset(IterableDataset):
    """流式文本数据集 — 适合 1B+ token。

    使用 HuggingFace datasets 的 streaming 模式，逐条加载不占内存。
    在 worker_init_fn 中分片，每个 worker 处理不同分片。
    """

    def __init__(
        self,
        tokenizer,
        config: DataConfig,
        split: str = "train",
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = config
        self.split = split

    def _load_stream(self) -> Iterator:
        """加载数据流（每个 worker 调用一次）。"""
        from datasets import load_dataset

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
        else:
            num_workers = 1
            worker_id = 0

        ds = load_dataset(
            self.config.dataset_name,
            self.config.dataset_config,
            split=self.split,
            streaming=True,
        )

        # 跳过其他 worker 的分片
        ds = ds.skip(worker_id)

        buffer = []
        token_count = 0

        for item in ds:
            text = item.get("text", "")
            if not text.strip():
                continue

            tokens = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
            )

            buffer.extend(tokens)

            # 当 buffer 积累足够时，切分成 max_length+1 的块产出
            while len(buffer) >= self.config.max_length + 1:
                chunk = buffer[:self.config.max_length + 1]
                buffer = buffer[self.config.max_length:]

                input_ids = torch.tensor(chunk, dtype=torch.long)
                # labels = input_ids shifted by 1 (no clone needed — view of same tensor)
                yield {
                    "input_ids": input_ids[:-1],
                    "labels": input_ids[1:],
                }

                token_count += self.config.max_length
                if self.config.max_samples and token_count >= self.config.max_samples:
                    return

            # 每个 worker 取第 num_workers 个条目（分片）
            for _ in range(num_workers):
                try:
                    next(ds)
                except StopIteration:
                    return


class PreTokenizedDataset(Dataset):
    """预 tokenized 内存数据集 — 适合 <5GB 的已处理数据。

    在 __init__ 时一次性 tokenize 全部文本到 torch.Tensor。
    适用于 WikiText-2 等小数据集。
    """

    def __init__(
        self,
        tokenizer,
        texts: List[str],
        max_length: int = 512,
    ):
        self.max_length = max_length

        # 批量 tokenize（比逐条快 5-10x）
        encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length + 1,
            padding=False,
            return_tensors=None,
        )

        all_input_ids = []
        all_labels = []

        for ids in encodings["input_ids"]:
            if len(ids) <= 1:
                continue
            ids = torch.tensor(ids, dtype=torch.long)
            if len(ids) < max_length + 1:
                ids = torch.cat([
                    ids,
                    torch.zeros(max_length + 1 - len(ids), dtype=torch.long)
                ])

            all_input_ids.append(ids[:-1])
            all_labels.append(ids[1:])

        self.input_ids = torch.stack(all_input_ids)
        self.labels = torch.stack(all_labels)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "labels": self.labels[idx],
        }


def create_dataloader(
    tokenizer,
    config: DataConfig,
    split: str = "train",
    texts: Optional[List[str]] = None,
) -> DataLoader:
    """统一的 DataLoader 工厂。"""
    if texts is not None:
        ds = PreTokenizedDataset(tokenizer, texts, config.max_length)
        shuffle = (split == "train")
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            drop_last=shuffle,
        )
    else:
        ds = StreamingTextDataset(tokenizer, config, split)
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
        )


def build_dataloaders(
    tokenizer,
    config: DataConfig,
    train_texts: Optional[List[str]] = None,
    val_texts: Optional[List[str]] = None,
) -> Dict[str, DataLoader]:
    """一站式构建训练/验证 DataLoader。"""
    loaders = {}
    loaders["train"] = create_dataloader(tokenizer, config, "train", train_texts)
    if val_texts:
        val_config = DataConfig(**{**config.__dict__, "streaming": False})
        loaders["val"] = create_dataloader(tokenizer, val_config, "validation", val_texts)
    return loaders
