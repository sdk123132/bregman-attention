import math, random, torch, gc, sys, json, os, time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from bregman_attn.model import patch_gpt2_with_bregman
from bregman_attn.data import wikitext2_loader

CFG = {
    'seed': 20260628,
    'psi_units': 256,
    'lr': 5.0e-4,
    'weight_decay': 0.0,
    'warmup': 500,
    'steps': 100,
    'micro_batch_seqs': 4,
    'accum_steps': 2,
    'seq_len': 1024,
}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, default='checkpoints')
    parser.add_argument('--max-time', type=int, default=280, help='Max seconds per invocation')
    args = parser.parse_args()

    out_dir = args.out_dir
    max_time = args.max_time
    os.makedirs(out_dir, exist_ok=True)
    total = CFG['steps']
    prefix = 'p4'

    # Find latest checkpoint
    start = 0
    for i in range(total, -1, -1):
        ck = os.path.join(out_dir, f'{prefix}_step_{i}.pt')
        if os.path.exists(ck):
            start = i
            break

    if start >= total:
        print(f'P4 already complete (start={start} >= total={total})')
        return

    end = total
    torch.manual_seed(CFG['seed'] + start)
    random.seed(CFG['seed'] + start)
    gc.collect(); torch.cuda.empty_cache()

    tok = GPT2TokenizerFast.from_pretrained('gpt2', local_files_only=True)
    tok.pad_token = tok.eos_token
    print('Loading model...')
    t_load = time.time()
    model = GPT2LMHeadModel.from_pretrained('gpt2', local_files_only=True).cuda()
    model = patch_gpt2_with_bregman(model, psi_units=CFG['psi_units'])
    print(f'Model loaded in {time.time()-t_load:.1f}s')

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=CFG['lr'], weight_decay=0.0)

    def lr_lambda(step):
        if step < CFG['warmup']:
            return step / CFG['warmup']
        prog = (step - CFG['warmup']) / max(1, CFG['steps'] - CFG['warmup'])
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = LambdaLR(opt, lr_lambda)

    ckpt_path = os.path.join(out_dir, f'{prefix}_step_{start}.pt')
    if start > 0 and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location='cuda')
        # Only load psi params (avoids 500MB full state dict load)
        psi_state = {k: v for k, v in state['model'].items() if 'psi' in k}
        model.load_state_dict(psi_state, strict=False)
        if 'optimizer' in state:
            opt.load_state_dict(state['optimizer'])
        if 'scheduler' in state:
            sched.load_state_dict(state['scheduler'])
        print(f'Resumed psi params from {ckpt_path} ({len(psi_state)} tensors)')
    elif start > 0:
        print(f'Warning: checkpoint {ckpt_path} not found, starting fresh')

    train_iter = wikitext2_loader(tok, split='train', batch_seqs=CFG['micro_batch_seqs'], seq_len=CFG['seq_len'], infinite=True)
    # Fallback: load pre-tokenized cache if available for faster startup
    cached_tokens = f'checkpoints/wikitext2_train_tokens.pt'
    if os.path.exists(cached_tokens):
        print('Loading pre-tokenized train data...')
        all_tokens = torch.load(cached_tokens)
        # Create a simple infinite loader from pre-tokenized data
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
        print(f'Pre-tokenized data: {n_batches} batches of {batch_seqs}×1024')

    t0 = time.time()
    losses = []
    grad_norms = []
    clamp_fracs = []

    for step in range(start, end):
        if time.time() - t0 > max_time:
            print(f'Time guard at step {step}, saving...')
            break

        t_step_start = time.time()
        opt.zero_grad()
        for micro in range(CFG['accum_steps']):
            batch = next(train_iter)
            t_fwd = time.time()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                out = model(input_ids=batch['input_ids'].cuda(), labels=batch['input_ids'].cuda())
                loss = out.loss / CFG['accum_steps']
            t_fwd_end = time.time()
            loss.backward()
            t_bwd_end = time.time()
            if step == 0 and micro == 0:
                print(f'  step 0 micro 0: data={t_fwd-t_step_start:.2f}s, fwd={t_fwd_end-t_fwd:.2f}s, bwd={t_bwd_end-t_fwd_end:.2f}s')
        
        # Collect clamp fractions
        step_clamps = []
        for block in model.transformer.h:
            if hasattr(block.attn, '_last_D'):
                D = block.attn._last_D
                frac = (D < 0).float().mean().item()
                step_clamps.append(frac)
                del block.attn._last_D

        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item() * CFG['accum_steps'])
        grad_norms.append(gn.item())
        if step_clamps:
            clamp_fracs.append(sum(step_clamps) / len(step_clamps))

        if step == 0 or step == 99 or (step + 1) % 20 == 0:
            cf = clamp_fracs[-1] if clamp_fracs else 0.0
            t_total = time.time() - t_step_start
            print(f'Step {step}: loss={losses[-1]:.4f}, gn={gn:.4f}, lr={sched.get_last_lr()[0]:.6f}, clamp={cf:.6f}, time={t_total:.2f}s')

        if torch.isnan(torch.tensor(losses[-1])):
            print(f'NaN at step {step}! Abort.')
            sys.exit(1)

    current_step = start + len(losses)
    # Save only psi params + optimizer state (avoids 500MB full checkpoint)
    psi_state = {k: v for k, v in model.state_dict().items() if 'psi' in k}
    next_ckpt = os.path.join(out_dir, f'{prefix}_step_{current_step}.pt')
    torch.save({
        'model': psi_state,
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
        'step': current_step,
    }, next_ckpt)
    print(f'Saved psi checkpoint ({len(psi_state)} tensors) to {next_ckpt}')

    # Append results
    result_path = os.path.join(out_dir, f'{prefix}_results.json')
    if os.path.exists(result_path):
        with open(result_path) as f:
            all_res = json.load(f)
    else:
        all_res = {'losses': [], 'grad_norms': [], 'clamp_fracs': [], 'times': []}
    all_res['losses'].extend(losses)
    all_res['grad_norms'].extend(grad_norms)
    all_res['clamp_fracs'].extend(clamp_fracs)
    all_res['times'].append(time.time() - t0)
    with open(result_path, 'w') as f:
        json.dump(all_res, f)

    print(f'\nBatch {start}->{current_step} complete. Time: {time.time()-t0:.1f}s')
    if current_step >= total:
        print('\n=== P4 COMPLETE ===')
        print(f'Step-0 loss: {all_res["losses"][0]:.4f}')
        print(f'Step-99 loss: {all_res["losses"][-1]:.4f}')
        print(f'Loss decreased: {all_res["losses"][-1] < all_res["losses"][0]}')
        print(f'Min loss: {min(all_res["losses"]):.4f} at step {all_res["losses"].index(min(all_res["losses"]))}')
        print(f'Max clamp_frac: {max(all_res["clamp_fracs"]):.6f}')
        print(f'Mean clamp_frac: {sum(all_res["clamp_fracs"])/len(all_res["clamp_fracs"]):.6f}')
        print(f'No NaN: {not any(torch.isnan(torch.tensor(l)) for l in all_res["losses"])}')


if __name__ == '__main__':
    main()
