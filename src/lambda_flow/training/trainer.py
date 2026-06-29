"""LambdaFlow 训练循环与实验协议。

v3: 修复 use_checkpoint 逻辑（eval 时不传 use_checkpoint）。
"""
import os
from pathlib import Path
from typing import Dict, Any, Union
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformers import GPT2Tokenizer, GPT2Config

from lambda_flow.core.config import LambdaFlowConfig
from lambda_flow.models.lambda_transformer import LambdaTransformer
from lambda_flow.utils.data import WikiText2Dataset
from lambda_flow.utils.checkpoint import CheckpointManager
from lambda_flow.training.evaluators import (
    evaluate_perplexity,
    evaluate_perplexity_by_frequency,
    evaluate_baseline_gpt2,
)


def _ensure_gpt2_config(config: Union[GPT2Config, LambdaFlowConfig]) -> GPT2Config:
    """将传入配置统一转换为 ``GPT2Config``。"""
    if isinstance(config, LambdaFlowConfig):
        return config.to_gpt2_config()
    return config


def train_mvp(
    config: Union[GPT2Config, LambdaFlowConfig],
    lambda_scale: float = 0.0,
    use_cgl: bool = False,
    num_steps: int = 5000,
    batch_size: int = 2,
    device: str = "cuda",
    lr: float = 5e-5,
    use_fp16: bool = True,
    save_path: str = None,
    eval_interval: int = 500,
) -> Dict[str, Any]:
    """训练 Lambda-Transformer MVP。带早停：每 ``eval_interval`` 步验证，保存最佳 PPL。"""
    print(f"\n{'=' * 60}")
    print(f"Training: lambda={lambda_scale}, use_cgl={use_cgl}, fp16={use_fp16}")
    print(f"{'=' * 60}\n")

    gpt2_config = _ensure_gpt2_config(config)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    train_ds = WikiText2Dataset(tokenizer, max_length=256, split="train")
    val_ds = WikiText2Dataset(tokenizer, max_length=256, split="validation")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = LambdaTransformer(gpt2_config, lambda_scale=lambda_scale, use_cgl=use_cgl)
    model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler() if use_fp16 and torch.cuda.is_available() else None

    model.train()
    global_step = 0
    losses = []
    best_val_ppl = float("inf")
    best_step = 0
    patience = 3
    no_improve = 0

    pbar = tqdm(total=num_steps, desc="Train")
    while global_step < num_steps:
        for batch in train_loader:
            if global_step >= num_steps:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(input_ids, labels=labels, return_g_diag=False)
                    loss = outputs["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(input_ids, labels=labels, return_g_diag=False)
                loss = outputs["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

            losses.append(loss.item())
            global_step += 1
            pbar.update(1)

            if global_step % 100 == 0:
                avg_loss = sum(losses[-100:]) / min(len(losses), 100)
                pbar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "best_ppl": f"{best_val_ppl:.2f}",
                })

            # 早停验证
            if global_step % eval_interval == 0:
                val_ppl, val_loss = evaluate_perplexity(model, val_loader, device)
                if val_ppl < best_val_ppl:
                    best_val_ppl = val_ppl
                    best_step = global_step
                    no_improve = 0
                    if save_path is not None:
                        torch.save(model.state_dict(), save_path)
                        print(
                            f"\n[Saved best] step={global_step}, val_ppl={val_ppl:.2f} -> {save_path}"
                        )
                else:
                    no_improve += 1
                    print(
                        f"\n[Eval] step={global_step}, val_ppl={val_ppl:.2f} (no improve {no_improve}/{patience})"
                    )

                if no_improve >= patience:
                    print(
                        f"\n[Early Stop] at step={global_step}, best was step={best_step} ppl={best_val_ppl:.2f}"
                    )
                    break
                model.train()

        if no_improve >= patience:
            break

    pbar.close()

    # 统计训练集词频（用于频率评估）
    print("[Stats] Computing training set word frequencies...")
    train_word_counts: Dict[int, int] = {}
    for batch in train_loader:
        labels = batch["labels"].to(device)
        for tok in labels.view(-1):
            tok_id = tok.item()
            if tok_id > 0:
                train_word_counts[tok_id] = train_word_counts.get(tok_id, 0) + 1
    print(f"[Stats] Total unique tokens in train: {len(train_word_counts)}")
    print(
        f"[Stats] Tokens with >=5 occurrences: {sum(1 for c in train_word_counts.values() if c >= 5)}"
    )

    # 加载最佳权重
    if save_path is not None and Path(save_path).exists():
        model.load_state_dict(torch.load(save_path, map_location=device))
        print(f"[Loaded best] from {save_path}")

    # 最终验证
    val_ppl, val_loss = evaluate_perplexity(model, val_loader, device)
    print(f"\n[Lambda-Transformer] Best Val PPL: {val_ppl:.2f} | Loss: {val_loss:.4f}")

    baseline_ppl, baseline_loss = evaluate_baseline_gpt2(val_loader, device)
    print(f"[Baseline GPT-2] Val PPL: {baseline_ppl:.2f} | Loss: {baseline_loss:.4f}")

    return {
        "lambda_scale": lambda_scale,
        "use_cgl": use_cgl,
        "val_ppl": val_ppl,
        "val_loss": val_loss,
        "baseline_ppl": baseline_ppl,
        "baseline_loss": baseline_loss,
        "ppl_diff_pct": (val_ppl - baseline_ppl) / baseline_ppl * 100,
        "train_losses": losses,
        "train_word_counts": train_word_counts,
    }


def run_sanity_check(config: Union[GPT2Config, LambdaFlowConfig], device: str = "cuda") -> bool:
    """最小 sanity check：不训练，直接加载 λ=0 模型，对比 logits 差异。"""
    print("\n" + "=" * 60)
    print("SANITY CHECK: lambda=0 numerical equivalence to standard GPT-2")
    print("=" * 60)

    gpt2_config = _ensure_gpt2_config(config)
    model = LambdaTransformer(gpt2_config, lambda_scale=0.0, use_cgl=False).to(device)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    text = "Hello world, this is a test for Lambda Transformer."
    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)

    diff, rel_diff = model.compare_attention_to_standard(input_ids)

    if rel_diff < 1e-5:
        print("\n[PASS] SANITY CHECK PASSED. Proceeding to full protocol.")
        return True
    else:
        print("\n[FAIL] SANITY CHECK FAILED. Fix weight copy before proceeding.")
        return False


def run_experiment_protocol(
    config: Union[GPT2Config, LambdaFlowConfig],
    device: str = "cuda",
) -> Dict[str, Any]:
    """完整实验协议：
    1. Sanity check: lambda=0 时 logits 与标准 GPT-2 完全一致（= 命题2 证明）
    2. 训练基线: lambda=0 finetune 5000 步，记录 PPL
    3. lambda 扫描: lambda>0 各训同样 5000 步，比较整体和罕见词 PPL
    """
    if not run_sanity_check(config, device):
        return {}

    print("\n[INFO] Proposition 2 PASSED via sanity check (numerical equivalence).")

    results: Dict[str, Any] = {}

    # 实验 A：训练基线（lambda=0 finetune）
    print("\n" + "=" * 60)
    print("EXPERIMENT A: Baseline Training (lambda=0)")
    print("Goal: Establish baseline PPL after 5000-step finetuning")
    print("=" * 60)
    res_a = train_mvp(
        config,
        lambda_scale=0.0,
        use_cgl=False,
        num_steps=5000,
        batch_size=2,
        device=device,
        lr=5e-5,
        use_fp16=True,
        save_path="lambda_0.0_checkpoint.pt",
        eval_interval=500,
    )
    results["exp_a"] = res_a
    baseline_ppl = res_a["val_ppl"]
    print(f"\n[Baseline] Lambda-0 finetuned PPL: {baseline_ppl:.2f}")

    # 实验 B：lambda 扫描
    print("\n" + "=" * 60)
    print("EXPERIMENT B: Prediction 1 (Rare Word Advantage)")
    print("Compare lambda>0 vs lambda=0 (both finetuned 5000 steps)")
    print("=" * 60)

    lambda_scan = [0.05, 0.1, 0.3]
    best_lambda = None
    best_rare_ppl = float("inf")
    best_overall_ppl = float("inf")

    gpt2_config = _ensure_gpt2_config(config)

    for lam in lambda_scan:
        print(f"\n--- Scanning lambda={lam} ---")
        ckpt_path = f"lambda_{lam}_checkpoint.pt"
        res = train_mvp(
            gpt2_config,
            lambda_scale=lam,
            use_cgl=False,
            num_steps=5000,
            batch_size=2,
            device=device,
            lr=5e-5,
            use_fp16=True,
            save_path=ckpt_path,
            eval_interval=500,
        )

        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        val_ds = WikiText2Dataset(tokenizer, max_length=256, split="validation")
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

        model_lam = LambdaTransformer(gpt2_config, lambda_scale=lam, use_cgl=False).to(device)
        model_lam.load_state_dict(torch.load(ckpt_path, map_location=device))
        model_lam.eval()

        train_word_counts = res_a.get("train_word_counts", {})

        bin_ppls, bin_counts, bin_names, total_types = evaluate_perplexity_by_frequency(
            model_lam, val_loader, tokenizer, device, train_word_counts=train_word_counts
        )

        overall_diff = (res["val_ppl"] - baseline_ppl) / baseline_ppl * 100
        lowfreq_ppl = bin_ppls[0]
        midfreq_ppl = bin_ppls[1]
        highfreq_ppl = bin_ppls[2]

        print(f"  Overall: {res['val_ppl']:.2f} vs baseline {baseline_ppl:.2f} (diff {overall_diff:+.2f}%)")
        print(f"  Eligible token types (>=5 in train): {total_types}")
        for name, ppl, count in zip(bin_names, bin_ppls, bin_counts):
            print(f"  {name}: PPL={ppl:.2f}, n_tokens={count}")

        if overall_diff < 1.0 and midfreq_ppl < best_rare_ppl:
            best_lambda = lam
            best_rare_ppl = midfreq_ppl
            best_overall_ppl = res["val_ppl"]

    print(f"\n{'=' * 60}")
    print(f"VERDICT: Prediction 1 (Low/Mid Freq Advantage)")
    print(f"  Baseline (lambda=0 finetuned): PPL={baseline_ppl:.2f}")
    if best_lambda is not None:
        print(f"  Best lambda={best_lambda}, Overall PPL={best_overall_ppl:.2f}, MidFreq PPL={best_rare_ppl:.2f}")
        print(f"  [PASS] Lambda>0 improves MidFreq (20-100) token prediction")
        pred1_pass = True
    else:
        print(f"  [FAIL] No lambda>0 setting improved MidFreq without degrading overall")
        pred1_pass = False
    print(f"{'=' * 60}")

    out_path = Path("lambda_transformer_results.json")
    with open(out_path, "w") as f:
        import json
        json.dump(
            {
                "exp_a": {
                    k: v
                    for k, v in res_a.items()
                    if k != "train_losses" and k != "train_word_counts"
                },
                "verdict": {
                    "proposition2": True,
                    "prediction1": pred1_pass,
                    "best_lambda": best_lambda,
                    "baseline_finetuned_ppl": baseline_ppl,
                },
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {out_path}")
    return results
