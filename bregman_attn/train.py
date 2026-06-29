# bregman_attn/train.py
import math
import yaml
import random
import torch
import torch.nn.functional as F
import json
import os
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from .model import patch_gpt2_with_bregman
from .data import wikitext2_loader
from .eval_ppl import evaluate_ppl

# --- Optional wandb ---
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    wandb = None


def _compute_baseline_ppl(model, tok):
    """Compute frozen GPT-2 baseline PPL on validation before any training."""
    model.eval()
    ppl = evaluate_ppl(model, tok, split="validation")
    model.train()
    return ppl


def _compute_hessian_deviation(psi, sample_q):
    """
    Compute per-layer mean ‖∇²ψ−I‖_F / ‖I‖_F.
    
    psi: ConvexPotential module
    sample_q: [N, dh] tensor (sampled query vectors)
    
    Returns: scalar, mean over N samples.
    """
    d = psi.dim
    I_norm = math.sqrt(d)  # ‖I‖_F
    
    with torch.no_grad():
        z = F.linear(sample_q, psi.W, psi.b)  # [N, num_units]
        sig = torch.sigmoid(z)
        sig_prime = sig * (1 - sig)  # [N, num_units]
        
        # G[i,j] = W[i]·W[j]
        G = torch.matmul(psi.W, psi.W.t())  # [num_units, num_units]
        
        # ‖H−I‖_F² = sum_{i,j} sig_prime_i * sig_prime_j * G[i,j]²
        # For each sample n: sum_{i,j} sp[n,i] * sp[n,j] * G[i,j]²
        sp = sig_prime  # [N, num_units]
        # G_sq = G^2  [num_units, num_units]
        G_sq = G ** 2
        # outer = sp[:, :, None] * sp[:, None, :]  [N, num_units, num_units]
        # frob_sq = (outer * G_sq[None, :, :]).sum(dim=(1,2))  [N]
        # More memory efficient:
        frob_sq = torch.einsum('ni,nj,ij->n', sp, sp, G_sq)
        
        ratios = (frob_sq ** 0.5) / I_norm  # [N]
    return ratios.mean().item()


def _log_startup(cfg, model, device):
    """Print step-0留底信息：commit, config, seed, GPU, torch version."""
    info = {
        "seed": cfg.get("seed"),
        "config": cfg,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    # 非 git repo：用当前代码 hash 作为 snapshot
    import hashlib
    src_files = [
        "bregman_attn/psi.py",
        "bregman_attn/attention.py",
        "bregman_attn/model.py",
        "bregman_attn/train.py",
        "bregman_attn/data.py",
        "bregman_attn/eval_ppl.py",
    ]
    h = hashlib.sha256()
    for f in src_files:
        if os.path.exists(f):
            with open(f, "rb") as fp:
                h.update(fp.read())
    info["code_snapshot_hash"] = h.hexdigest()[:16]
    
    print("=" * 60)
    print("S3 STARTUP RECORD")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print("=" * 60)
    return info


def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True).cuda()
    model = patch_gpt2_with_bregman(model, psi_units=cfg["psi_units"])

    # Startup logging
    startup_info = _log_startup(cfg, model, 0)
    
    # Baseline PPL (frozen GPT-2) — abort guard reference
    baseline_ppl = _compute_baseline_ppl(model, tok)
    print(f"Baseline GPT-2 val PPL: {baseline_ppl:.4f}")
    startup_info["baseline_ppl"] = baseline_ppl

    # Wandb init
    if HAS_WANDB and cfg.get("use_wandb", False):
        wandb.init(project=cfg.get("wandb_project", "bregman_attn"), config=cfg)
        wandb.log({"startup": startup_info})

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0, "No trainable parameters!"
    opt = AdamW(trainable, lr=cfg["lr"], weight_decay=0.0)

    def lr_lambda(step):
        warmup = cfg.get("warmup", 500)
        total = cfg.get("steps", 5000)
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = LambdaLR(opt, lr_lambda)

    train_iter = wikitext2_loader(
        tok, split="train",
        batch_seqs=cfg.get("micro_batch_seqs", 4),
        seq_len=1024, infinite=True
    )

    best_val = float("inf")
    patience = 0
    model.train()

    accum_steps = cfg.get("accum_steps", 2)
    
    # Abort guard state
    d_clamp_fractions = []  # 用于 EMA
    d_clamp_ema_alpha = 0.1
    d_clamp_ema = 0.0
    
    for step in range(cfg["steps"]):
        opt.zero_grad()
        step_clamp_fracs = []  # 本 step 所有 micro-batch 的 clamp fraction
        for micro in range(accum_steps):
            batch = next(train_iter)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            ):
                out = model(
                    input_ids=batch["input_ids"].cuda(),
                    labels=batch["input_ids"].cuda(),
                )
                loss = out.loss / accum_steps
            loss.backward()
            
            # 收集每个 attention 层的 D.clamp fraction（从 _last_D 计算）
            # 注意：_last_D 在 forward 中被保存，但只在训练模式下可用
            # 我们需要从 attention 模块的 hook 或 saved tensor 获取
            # 由于 attention.py 中 warning 只在 > 0.01 时打印，我们需要显式收集
        
        # 手动收集 clamp fraction：前向时 hook 保存
        # 简化：在 attention.py 中增加一个 _last_clamp_frac 属性
        # 这里我们直接通过 hook 获取
        
        # 实际上，在 attention.py 中 forward 已经保存了 _last_D
        # 我们可以在这里计算 clamp fraction
        for block in model.transformer.h:
            attn = block.attn
            if hasattr(attn, "_last_D"):
                D = attn._last_D
                frac = (D < 0).float().mean().item()
                step_clamp_fracs.append(frac)
                # 清理，避免内存泄漏
                del attn._last_D
        
        if step_clamp_fracs:
            avg_frac = sum(step_clamp_fracs) / len(step_clamp_fracs)
            d_clamp_ema = d_clamp_ema * (1 - d_clamp_ema_alpha) + avg_frac * d_clamp_ema_alpha
        
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        
        # Logging every 50 steps
        if (step + 1) % 50 == 0 or step == 0:
            log_dict = {
                "train/step": step,
                "train/loss": loss.item() * accum_steps,
                "train/lr": sched.get_last_lr()[0],
                "train/grad_norm": gn,
                "train/d_clamp_frac_ema": d_clamp_ema,
            }
            
            # (c) per-layer hessian deviation
            if (step + 1) % 200 == 0 or step == 0:
                hess_devs = {}
                for idx, block in enumerate(model.transformer.h):
                    psi = block.attn.psi
                    # 用一个随机样本来估计（取第一个 head 的 q 均值）
                    sample = torch.randn(16, psi.dim, device=psi.W.device) * 0.1
                    dev = _compute_hessian_deviation(psi, sample)
                    hess_devs[f"hess_dev_layer_{idx}"] = dev
                log_dict["hess/mean"] = sum(hess_devs.values()) / len(hess_devs)
                for k, v in hess_devs.items():
                    log_dict[f"hess/{k}"] = v
            
            # (d) per-layer psi grad norm
            if (step + 1) % 200 == 0 or step == 0:
                for idx, block in enumerate(model.transformer.h):
                    psi = block.attn.psi
                    grad_norm = 0.0
                    if psi.W.grad is not None:
                        grad_norm = psi.W.grad.norm().item()
                    log_dict[f"psi_grad_norm/layer_{idx}"] = grad_norm
            
            print(f"Step {step}: loss={log_dict['train/loss']:.4f}, lr={log_dict['train/lr']:.6f}, gn={gn:.4f}, d_clamp_ema={d_clamp_ema:.6f}")
            if HAS_WANDB and cfg.get("use_wandb", False):
                wandb.log(log_dict)
        
        # Abort guards (hard triggers, no silent except)
        if step > 500 and (step + 1) % 100 == 0:
            # Check PPL divergence
            model.eval()
            val_ppl = evaluate_ppl(model, tok, split="validation")
            model.train()
            if val_ppl > baseline_ppl * 1.5:
                abort_msg = f"ABORT: PPL diverged > 1.5x baseline ({val_ppl:.2f} > {baseline_ppl * 1.5:.2f}) at step {step}"
                print(abort_msg)
                _write_abort_report(cfg, step, abort_msg, val_ppl=val_ppl, baseline_ppl=baseline_ppl)
                raise RuntimeError(abort_msg)
            
            # Check hessian deviation
            if step > 1000:
                hess_devs = []
                for idx, block in enumerate(model.transformer.h):
                    psi = block.attn.psi
                    sample = torch.randn(16, psi.dim, device=psi.W.device) * 0.1
                    dev = _compute_hessian_deviation(psi, sample)
                    hess_devs.append(dev)
                hess_mean = sum(hess_devs) / len(hess_devs)
                if hess_mean < 0.01:
                    abort_msg = f"ABORT: ψ not learning, Hessian still ≈ I (mean deviation {hess_mean:.4f} < 0.01) at step {step}"
                    print(abort_msg)
                    _write_abort_report(cfg, step, abort_msg, hess_mean=hess_mean)
                    raise RuntimeError(abort_msg)
        
        # Abort guard: D clamp fraction EMA — checked every step (no step threshold)
        if d_clamp_ema > 0.05:
            abort_msg = f"ABORT: D matrix negative rate too high (EMA {d_clamp_ema:.4f} > 0.05) at step {step}, ψ convexity may be numerically broken"
            print(abort_msg)
            _write_abort_report(cfg, step, abort_msg, d_clamp_ema=d_clamp_ema)
            raise RuntimeError(abort_msg)
        
        # Standard eval every 500 steps
        if (step + 1) % cfg.get("eval_every", 500) == 0:
            model.eval()
            val_ppl = evaluate_ppl(model, tok, split="validation")
            model.train()
            print(f"Step {step + 1}: val PPL = {val_ppl:.4f}")
            
            log_dict = {"val/ppl": val_ppl}
            if HAS_WANDB and cfg.get("use_wandb", False):
                wandb.log(log_dict)
            
            if val_ppl < best_val - 1e-3:
                best_val = val_ppl
                patience = 0
                torch.save(model.state_dict(), cfg["ckpt"])
                print(f"  -> new best, saved to {cfg['ckpt']}")
            else:
                patience += 1
                print(f"  -> patience {patience}/3")
                if patience >= 3:
                    print("Early stop triggered.")
                    break

    print(f"Training finished. Best val PPL = {best_val:.4f}")
    if HAS_WANDB and cfg.get("use_wandb", False):
        wandb.finish()


def _write_abort_report(cfg, step, msg, **kwargs):
    """Write abort report to report/s3_abort_{step}.json"""
    os.makedirs("report", exist_ok=True)
    report = {
        "step": step,
        "message": msg,
        "config": cfg,
        "timestamp": str(torch.cuda.Event(enable_timing=False)),  # placeholder
        **kwargs,
    }
    import time
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(f"report/s3_abort_{step}.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Abort report written to report/s3_abort_{step}.json")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
