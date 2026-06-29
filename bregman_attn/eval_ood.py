# bregman_attn/eval_ood.py
"""OOD AUROC 评测。

对每个信号 s(x)（每个样本一个标量），sklearn roc_auc_score(labels, s)，不做方向翻转。
候选信号（每个都要算）：
  1. s_bregman_layer_ℓ(x)：layer ℓ 的 BregmanAttention 出口取 D[i,i] 的 token mean
  2. s_bregman_psi_layer_ℓ(x)：psi(q) 在 layer ℓ 的 token mean
  3. s_bregman_hess_layer_ℓ(x)：trace(∇²ψ(q)) - d 在 layer ℓ 的 token mean

选层方式：在 ood-dev 上对每个信号选 best ℓ，在 ood-test 上报 AUROC。
"""
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from .data import load_ood_data, tokenize_ood_texts


# ------------------------------------------------------------------
# 信号提取
# ------------------------------------------------------------------

def _extract_bregman_signals(model, input_ids):
    """通过 BregmanAttention 内部保存的标量提取信号。

    返回 dict: {
        "bregman_diag_layer_ℓ": [B] 张量,
        "bregman_psi_layer_ℓ":  [B] 张量,
        "bregman_hess_layer_ℓ": [B] 张量,
    }
    """
    model.eval()
    with torch.no_grad():
        _ = model(input_ids)

    results = {}
    device = next(model.parameters()).device
    for idx, block in enumerate(model.transformer.h):
        attn = block.attn
        if not hasattr(attn, "_last_D"):
            continue
        # D[i,i] token mean
        D = attn._last_D  # [B, H, S, S]
        diag = D.diagonal(dim1=-2, dim2=-1)  # [B, H, S]
        results[f"bregman_diag_layer_{idx}"] = diag.mean(dim=(1, 2)).cpu()

        # psi(q) token mean
        psi_q = attn._last_psi_q  # [B, H, S]
        results[f"bregman_psi_layer_{idx}"] = psi_q.mean(dim=(1, 2)).cpu()

        # hess trace token mean
        hess = attn._last_hess_trace  # [B, H, S]
        results[f"bregman_hess_layer_{idx}"] = hess.mean(dim=(1, 2)).cpu()

        # 清理，避免内存泄漏
        del attn._last_D, attn._last_psi_q, attn._last_hess_trace

    return results


def _extract_softmax_entropy(model, input_ids):
    """最后一层 next-token softmax 熵的 token mean。"""
    model.eval()
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # [B, S, V]
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)  # [B, S]
    return entropy.mean(dim=-1).cpu()


def _extract_mahalanobis_scores(model, input_ids, fit_stats):
    """计算 Mahalanobis 距离。

    fit_stats: dict {layer_idx: (mean, cov_inv)}，从 WikiText-2 train 拟合。
    """
    # 提取所有 layer 的 hidden states
    hiddens = {}
    handles = []

    def make_hook(idx):
        def hook(module, _in, out):
            if isinstance(out, tuple):
                out = out[0]
            hiddens[idx] = out.detach()
        return hook

    for idx, block in enumerate(model.transformer.h):
        handles.append(block.register_forward_hook(make_hook(idx)))

    model.eval()
    with torch.no_grad():
        _ = model(input_ids)

    for h in handles:
        h.remove()

    device = next(model.parameters()).device
    scores = {}
    for idx, h in hiddens.items():
        if idx not in fit_stats:
            continue
        mean, cov_inv = fit_stats[idx]
        mean = mean.to(device)
        cov_inv = cov_inv.to(device)
        # h: [B, S, D]
        B, S, D = h.shape
        # 对最后一个 token 取特征
        h_last = h[:, -1, :]  # [B, D]
        diff = h_last - mean  # [B, D]
        # Mahalanobis: diff^T @ cov_inv @ diff
        md = (diff * (cov_inv @ diff.T).T).sum(dim=-1)  # [B]
        scores[f"mahalanobis_layer_{idx}"] = md.cpu()

    return scores


# ------------------------------------------------------------------
# 主评测函数
# ------------------------------------------------------------------

def evaluate_signals(model, tok, texts, labels, batch_size=8, fit_stats=None):
    """对一批文本计算所有信号。返回 dict: {signal_name: [N] numpy array}。"""
    device = next(model.parameters()).device
    N = len(texts)

    results = {}
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_texts = texts[start:end]
        batch_ids = tokenize_ood_texts(tok, batch_texts).to(device)

        # Bregman 信号
        breg = _extract_bregman_signals(model, batch_ids)
        for k, v in breg.items():
            if k not in results:
                results[k] = []
            results[k].append(v)

        # softmax entropy
        ent = _extract_softmax_entropy(model, batch_ids)
        if "softmax_entropy" not in results:
            results["softmax_entropy"] = []
        results["softmax_entropy"].append(ent)

        # Mahalanobis
        if fit_stats is not None:
            mah = _extract_mahalanobis_scores(model, batch_ids, fit_stats)
            for k, v in mah.items():
                if k not in results:
                    results[k] = []
                results[k].append(v)

    # 合并 batch
    import numpy as np
    merged = {}
    for k, vlist in results.items():
        merged[k] = torch.cat(vlist).numpy()
    return merged


def compute_aurocs(labels, signals):
    """对每个信号计算 AUROC。"""
    aurocs = {}
    for name, vals in signals.items():
        if vals is None or len(vals) == 0:
            continue
        try:
            auroc = roc_auc_score(labels, vals)
        except ValueError:
            auroc = float("nan")
        aurocs[name] = auroc
    return aurocs


def select_best_layer(aurocs, prefix="bregman_diag_layer_"):
    """从 aurocs dict 中选出 best layer。"""
    best_auroc = -1.0
    best_layer = -1
    for name, auroc in aurocs.items():
        if name.startswith(prefix):
            layer = int(name.split("_")[-1])
            if auroc > best_auroc:
                best_auroc = auroc
                best_layer = layer
    return best_layer, best_auroc


def evaluate_ood(model, tok, task: str, split: str = "test", fit_stats=None, selected_layers=None):
    """对单个 task 和 split 做 OOD AUROC 评测。

    selected_layers: dict {signal_prefix: layer_idx}，在 ood-test 上固定使用。
    """
    (dev_ids, test_ids), texts, labels = load_ood_data(task, tok)
    ids = dev_ids if split == "dev" else test_ids
    sub_texts = [texts[i] for i in ids]
    sub_labels = [labels[i] for i in ids]

    signals = evaluate_signals(model, tok, sub_texts, sub_labels, fit_stats=fit_stats)
    aurocs = compute_aurocs(sub_labels, signals)

    if split == "dev" and selected_layers is None:
        # 在 dev 上选 best layer
        selected_layers = {}
        for prefix in ["bregman_diag_layer_", "bregman_psi_layer_", "bregman_hess_layer_"]:
            layer, auroc = select_best_layer(aurocs, prefix=prefix)
            selected_layers[prefix] = layer
            print(f"  {prefix} best layer = {layer}, AUROC = {auroc:.4f}")

    return aurocs, selected_layers


def fit_mahalanobis_stats(model, tok, n_samples=5000, batch_size=8):
    """在 WikiText-2 train 上拟合 Mahalanobis 统计量。"""
    from .data import wikitext2_loader
    import torch

    device = next(model.parameters()).device
    loader = wikitext2_loader(tok, split="train", batch_seqs=batch_size, seq_len=1024, infinite=True)

    hiddens = {i: [] for i in range(len(model.transformer.h))}
    handles = []

    def make_hook(idx):
        def hook(module, _in, out):
            if isinstance(out, tuple):
                out = out[0]
            hiddens[idx].append(out[:, -1, :].detach().cpu())
        return hook

    for idx, block in enumerate(model.transformer.h):
        handles.append(block.register_forward_hook(make_hook(idx)))

    model.eval()
    with torch.no_grad():
        for _ in range(n_samples // batch_size):
            batch = next(loader)
            _ = model(batch["input_ids"].to(device))

    for h in handles:
        h.remove()

    stats = {}
    for idx, hlist in hiddens.items():
        H = torch.cat(hlist, dim=0)  # [N, D]
        mean = H.mean(dim=0)
        # 使用协方差矩阵的逆（或伪逆）
        cov = ((H - mean).T @ (H - mean)) / (H.size(0) - 1)
        # 正则化：加小量对角项
        cov_reg = cov + 1e-4 * torch.eye(cov.size(0))
        try:
            cov_inv = torch.linalg.inv(cov_reg)
        except torch.linalg.LinAlgError:
            cov_inv = torch.linalg.pinv(cov_reg)
        stats[idx] = (mean, cov_inv)

    return stats


if __name__ == "__main__":
    import argparse, os, yaml
    from transformers import GPT2TokenizerFast, GPT2LMHeadModel
    from .model import patch_gpt2_with_bregman

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--split", default="ood-test", choices=["ood-dev", "ood-test"],
                        help="OOD split: only ood-dev (for layer selection) or ood-test (for final report) allowed")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--psi-zero", action="store_true", help="Force psi to 0.5||x||^2 (untrained) baseline")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda()
    model = patch_gpt2_with_bregman(model, psi_units=cfg.get("psi_units", 256))
    ckpt = cfg.get("ckpt", "checkpoints/bregman_gpt2.pt")
    if os.path.exists(ckpt) and not args.psi_zero:
        model.load_state_dict(torch.load(ckpt, map_location="cuda"), strict=False)

    if args.psi_zero:
        print("=== psi-zero baseline: freezing psi to 0.5||x||^2 ===")
        for block in model.transformer.h:
            if hasattr(block.attn, "psi"):
                with torch.no_grad():
                    block.attn.psi.W.zero_()
                    block.attn.psi.b.zero_()
                block.attn.psi.W.requires_grad_(False)
                block.attn.psi.b.requires_grad_(False)

    fit_stats = None
    if args.baseline == "mahalanobis":
        print("Fitting Mahalanobis stats on WikiText-2 train...")
        fit_stats = fit_mahalanobis_stats(model, tok, n_samples=5000, batch_size=8)

    aurocs, selected = evaluate_ood(model, tok, task=args.task, split=args.split, fit_stats=fit_stats)
    print(f"\nAUROCs ({args.task} {args.split}):")
    for name, val in sorted(aurocs.items()):
        print(f"  {name}: {val:.4f}")

