#!/usr/bin/env python
"""S3 可恢复训练脚本。每次调用自动从最新 checkpoint 续传，限时后保存并退出。"""
import math, random, torch, gc, sys, json, os, time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from bregman_attn.model import patch_gpt2_with_bregman
from bregman_attn.data import wikitext2_loader
from bregman_attn.eval_ppl import evaluate_ppl

CFG = {
    'seed': 20260628,
    'psi_units': 256,
    'lr': 5.0e-4,
    'weight_decay': 0.0,
    'warmup': 500,
    'steps': 1000,  # 快速 G1/G2 预判：1000 steps
    'micro_batch_seqs': 4,
    'accum_steps': 2,
    'seq_len': 1024,
    'eval_every': 500,
    'ckpt': 'checkpoints/bregman_gpt2_quick.pt',
}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, default='checkpoints')
    parser.add_argument('--max-time', type=int, default=280, help='Max seconds per invocation before auto-save and exit')
    args = parser.parse_args()

    out_dir = args.out_dir
    max_time = args.max_time
    os.makedirs(out_dir, exist_ok=True)
    total = CFG['steps']

    # Find the latest checkpoint
    start = 0
    best_val = float('inf')
    patience = 0
    for i in range(total, -1, -1):
        ck = os.path.join(out_dir, f's3_step_{i}.pt')
        if os.path.exists(ck):
            state = torch.load(ck, map_location='cpu')
            start = state.get('step', i)
            best_val = state.get('best_val', float('inf'))
            patience = state.get('patience', 0)
            break

    if start >= total:
        print(f'S3 already complete (start={start} >= total={total})')
        return

    end = total
    torch.manual_seed(CFG['seed'] + start)
    random.seed(CFG['seed'] + start)
    gc.collect(); torch.cuda.empty_cache()

    tok = GPT2TokenizerFast.from_pretrained('gpt2', local_files_only=True)
    tok.pad_token = tok.eos_token
    print('Loading model...')
    model = GPT2LMHeadModel.from_pretrained('gpt2', local_files_only=True).cuda()
    model = patch_gpt2_with_bregman(model, psi_units=CFG['psi_units'])
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=CFG['lr'], weight_decay=0.0)

    def lr_lambda(step):
        if step < CFG['warmup']:
            return step / CFG['warmup']
        prog = (step - CFG['warmup']) / max(1, CFG['steps'] - CFG['warmup'])
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = LambdaLR(opt, lr_lambda)

    ckpt_path = os.path.join(out_dir, f's3_step_{start}.pt')
    if start > 0 and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location='cuda')
        # Only load psi params (avoids 500MB full state dict load)
        psi_state = {k: v for k, v in state['model'].items() if 'psi' in k}
        model.load_state_dict(psi_state, strict=False)
        if 'optimizer' in state:
            opt.load_state_dict(state['optimizer'])
        if 'scheduler' in state:
            sched.load_state_dict(state['scheduler'])
        best_val = state.get('best_val', float('inf'))
        patience = state.get('patience', 0)
        print(f'Resumed psi params from {ckpt_path} ({len(psi_state)} tensors)')
    elif start > 0:
        print(f'Warning: checkpoint {ckpt_path} not found, starting from scratch with offset seed')

    train_iter = wikitext2_loader(tok, split='train', batch_seqs=CFG['micro_batch_seqs'], seq_len=CFG['seq_len'], infinite=True)
    # Fallback: load pre-tokenized cache for faster startup
    cached_tokens = 'checkpoints/wikitext2_train_tokens.pt'
    if os.path.exists(cached_tokens):
        print('Loading pre-tokenized train data...')
        all_tokens = torch.load(cached_tokens)
        n_batches = all_tokens.size(0)
        batch_seqs = CFG['micro_batch_seqs']
        def cached_loader():
            idx = 0
            while True:
                if idx + batch_seqs > n_batches:
                    idx = 0
                batch = all_tokens[idx: idx + batch_seqs]
                idx += batch_seqs
                yield {'input_ids': batch}
        train_iter = cached_loader()
        print(f'Pre-tokenized data: {n_batches} batches of {batch_seqs}x1024')

    model.train()

    t0 = time.time()
    losses = []
    grad_norms = []
    current_step = start  # 初始化，避免 time guard break 时未定义
    for step in range(start, end):
        if time.time() - t0 > max_time:
            print(f'Time guard triggered at step {step}, saving checkpoint...')
            break

        opt.zero_grad()
        for micro in range(CFG['accum_steps']):
            batch = next(train_iter)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                out = model(input_ids=batch['input_ids'].cuda(), labels=batch['input_ids'].cuda())
                loss = out.loss / CFG['accum_steps']
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        current_step = step + 1
        losses.append(loss.item() * CFG['accum_steps'])
        grad_norms.append(gn.item())

        if step == 0 or (step + 1) % 50 == 0 or (step + 1) % 10 == 0 and step < 20:
            t = time.time() - t0
            print(f'Step {step}: loss={losses[-1]:.4f}, gn={gn:.4f}, lr={sched.get_last_lr()[0]:.6f}, elapsed={t:.1f}s')

        if torch.isnan(torch.tensor(losses[-1])):
            print(f'NaN at step {step}! Abort.')
            sys.exit(1)

        # Standard eval every 500 steps
        if (step + 1) % CFG['eval_every'] == 0:
            model.eval()
            val_ppl = evaluate_ppl(model, tok, split='validation')
            model.train()
            print(f'Step {step + 1}: val PPL = {val_ppl:.4f}')
            if val_ppl < best_val - 1e-3:
                best_val = val_ppl
                patience = 0
                torch.save(model.state_dict(), CFG['ckpt'])
                print(f'  -> new best, saved to {CFG["ckpt"]}')
            else:
                patience += 1
                print(f'  -> patience {patience}/3')
                if patience >= 3:
                    print('Early stop triggered.')
                    end = step + 1
                    break

    # Save only psi params (avoids 500MB full checkpoint)
    psi_state = {k: v for k, v in model.state_dict().items() if 'psi' in k}
    next_ckpt = os.path.join(out_dir, f's3_step_{current_step}.pt')
    torch.save({
        'model': psi_state,
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
        'step': current_step,
        'best_val': best_val,
        'patience': patience,
    }, next_ckpt)
    print(f'Saved psi checkpoint ({len(psi_state)} tensors) to {next_ckpt}')

    # Append results
    result_path = os.path.join(out_dir, 's3_results.json')
    if os.path.exists(result_path):
        with open(result_path) as f:
            all_res = json.load(f)
    else:
        all_res = {'losses': [], 'grad_norms': [], 'times': [], 'val_ppls': []}
    all_res['losses'].extend(losses)
    all_res['grad_norms'].extend(grad_norms)
    all_res['times'].append(time.time() - t0)
    with open(result_path, 'w') as f:
        json.dump(all_res, f)

    print(f'\nBatch {start}->{current_step} complete. Total time: {time.time()-t0:.1f}s')
    if current_step >= total:
        print('\n=== S3 COMPLETE ===')
        print(f'Step-0 loss: {all_res["losses"][0]:.4f}')
        print(f'Step-{total-1} loss: {all_res["losses"][-1]:.4f}')
        print(f'Loss decreased: {all_res["losses"][-1] < all_res["losses"][0]}')
        print(f'Min loss: {min(all_res["losses"]):.4f} at step {all_res["losses"].index(min(all_res["losses"]))}')
        print(f'Max grad_norm: {max(all_res["grad_norms"]):.4f}')
        print(f'No NaN: {not any(torch.isnan(torch.tensor(l)) for l in all_res["losses"])}')
        print(f'Best val PPL: {best_val:.4f}')

if __name__ == '__main__':
    main()
