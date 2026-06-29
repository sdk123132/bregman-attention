"""Λ-Flow v2 训练器 — 面向 1B+ token 的生产级训练。

v3 优化：
- itertools.cycle 替代 try/except StopIteration
- loss 累积在 float32 下进行（避免 fp16 .item() 额外转换）
- 梯度累积 + AMP + GradScaler
- 选择性 checkpointing + 条件化 g_diags
"""
import os
import time
import itertools
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np


@dataclass
class TrainConfig:
    """训练超参数配置。"""
    # 训练规模
    num_steps: int = 10000
    batch_size: int = 8
    gradient_accumulation_steps: int = 4  # 有效 batch = batch_size × accum_steps

    # 优化器
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_grad_norm: float = 1.0

    # 混合精度
    use_amp: bool = True
    amp_dtype: str = "float16"  # "float16" or "bfloat16"

    # Checkpointing
    selective_checkpoint: bool = True  # 仅深层开启
    checkpoint_layers_from: int = 6    # 从第 N 层开始

    # 评估
    eval_interval: int = 500
    patience: int = 3
    min_delta: float = 0.01

    # 性能
    use_torch_compile: bool = False    # PyTorch 2.0+ torch.compile
    compile_mode: str = "reduce-overhead"

    # 输出
    save_dir: str = "./checkpoints"
    log_interval: int = 50


class LambdaTrainerV2:
    """生产级 Λ-Flow 训练器。

    使用方式：
        trainer = LambdaTrainerV2(model, train_loader, val_loader, config)
        trainer.train(lambda_scale=0.05, save_path="lambda_0.05.pt")
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader=None,
        config: TrainConfig = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or TrainConfig()
        self.device = next(model.parameters()).device

        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        # 混合精度
        self.scaler = GradScaler(enabled=self.config.use_amp)

        # torch.compile（PyTorch 2.0+）
        if self.config.use_torch_compile and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(
                    self.model,
                    mode=self.config.compile_mode,
                    fullgraph=False,
                )
            except Exception:
                pass

        # 训练状态
        self.global_step = 0
        self.best_loss = float("inf")
        self.best_step = 0
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []

    def _lr_schedule(self, step: int) -> float:
        """线性 warmup + 余弦衰减。"""
        if step < self.config.warmup_steps:
            return self.config.lr * step / self.config.warmup_steps

        progress = (step - self.config.warmup_steps) / max(
            self.config.num_steps - self.config.warmup_steps, 1
        )
        return self.config.lr * 0.5 * (1.0 + np.cos(np.pi * progress))

    def train(
        self,
        lambda_scale: float = 0.01,
        save_path: Optional[str] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """主训练循环。"""
        self.model.train()
        os.makedirs(self.config.save_dir, exist_ok=True)

        pbar = tqdm(total=self.config.num_steps, desc=f"λ={lambda_scale}")
        accum_loss = 0.0
        accum_steps = 0
        start_time = time.time()
        tokens_processed = 0

        # itertools.cycle 避免每次 StopIteration 重建迭代器
        data_iter = itertools.cycle(self.train_loader)

        for step in range(self.config.num_steps):
            # 学习率调度
            lr = self._lr_schedule(step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # 梯度累积
            self.optimizer.zero_grad()
            # 用 float32 累积 micro_loss（避免 fp16 .item() 的额外转换）
            micro_loss_f32 = 0.0

            for micro_step in range(self.config.gradient_accumulation_steps):
                batch = next(data_iter)

                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                with autocast(
                    device_type="cuda",
                    dtype=torch.float16 if self.config.amp_dtype == "float16" else torch.bfloat16,
                    enabled=self.config.use_amp,
                ):
                    outputs = self.model(
                        input_ids=input_ids,
                        labels=labels,
                        return_g_diag=False,  # 训练时不需要收集 g_diag
                    )
                    loss = outputs["loss"] / self.config.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
                micro_loss_f32 += loss.item()
                tokens_processed += input_ids.numel()

            # 梯度裁剪 + 更新
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 记录
            accum_loss += micro_loss_f32
            accum_steps += 1
            self.global_step += 1

            if self.global_step % self.config.log_interval == 0:
                avg_loss = accum_loss / accum_steps
                self.train_losses.append(avg_loss)
                pbar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "lr": f"{lr:.2e}",
                    "tok/s": f"{tokens_processed/(time.time()-start_time):.0f}",
                })
                accum_loss = 0.0
                accum_steps = 0

            # 评估
            if self.val_loader and self.global_step % self.config.eval_interval == 0:
                val_loss = self._evaluate()
                self.val_losses.append((self.global_step, val_loss))
                self.model.train()

                if val_loss < self.best_loss - self.config.min_delta:
                    self.best_loss = val_loss
                    self.best_step = self.global_step
                    self.patience_counter = 0
                    if save_path:
                        self._save_checkpoint(save_path, lambda_scale, val_loss)
                else:
                    self.patience_counter += 1

                if self.patience_counter >= self.config.patience:
                    pbar.write(f"早停 @ step {self.global_step}, best loss={self.best_loss:.4f}")
                    break

            pbar.update(1)
            if progress_callback:
                progress_callback(self.global_step, self.config.num_steps)

        pbar.close()
        elapsed = time.time() - start_time

        return {
            "lambda_scale": lambda_scale,
            "final_step": self.global_step,
            "best_loss": self.best_loss,
            "best_step": self.best_step,
            "tokens_processed": tokens_processed,
            "elapsed_seconds": elapsed,
            "tokens_per_second": tokens_processed / elapsed,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }

    def _evaluate(self) -> float:
        """验证集评估。"""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                with autocast(
                    device_type="cuda",
                    dtype=torch.float16 if self.config.amp_dtype == "float16" else torch.bfloat16,
                    enabled=self.config.use_amp,
                ):
                    outputs = self.model(
                        input_ids=input_ids,
                        labels=labels,
                        return_g_diag=False,
                    )

                total_loss += outputs["loss"].item() * input_ids.numel()
                total_tokens += input_ids.numel()

        return total_loss / max(total_tokens, 1)

    def _save_checkpoint(self, path: str, lambda_scale: float, val_loss: float):
        """保存 checkpoint。"""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "lambda_scale": lambda_scale,
            "global_step": self.global_step,
            "best_loss": val_loss,
            "config": self.config,
        }, path)


def train_lambda_scale(
    model: nn.Module,
    train_loader,
    val_loader,
    lambda_scale: float,
    config: TrainConfig = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """快捷函数：训练单个 λ 值。"""
    trainer = LambdaTrainerV2(model, train_loader, val_loader, config)
    return trainer.train(lambda_scale, save_path)
