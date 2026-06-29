import math, random, torch, gc, sys, json, os, time
from pathlib import Path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from bregman_attn.model import patch_gpt2_with_bregman
from bregman_attn.data import wikitext2_loader

CFG = {
    'seed': 20260628,
    'psi_units': 256,
    'lr': 5e-4,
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
    parser.add_argument('--max-time', type=int, default=240, help='Max seconds per invocation before auto-save and exit')
    args = parser.parse_args()

    out_dir = args.out_dir
    max_time = args.max_time
    os.makedirs(out_dir, exist_ok=True)
    total = CFG['steps']

    # Find the latest checkpoint
    start = 0
    for i in range(total, -1, -1):
        ck = os.path.join(out_dir, f's2_step_{i}.pt')
        if os.path.exists(ck):
            start = i
            break

    if start >= total:
        print(f'S2 already complete (start={start} >= total={total})')
        return

    end = total
    torch.manual_seed(CFG['seed'] + start)
    random.seed(CFG['seed'] + start)
    gc.collect(); torch.cuda.empty_cache()

    tok = GPT2TokenizerFast.from_pretrained('gpt2', local_files_only=True)
    tok.pad_token = tok.eos_token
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

    ckpt_path = os.path.join(out_dir, f's2_step_{start}.pt')
    if start > 0 and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location='cuda')
        model.load_state_dict(state['model'], strict=False)
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        print(f'Resumed from {ckpt_path}')
    elif start > 0:
        print(f'Warning: checkpoint {ckpt_path} not found, starting from scratch with offset seed')

    train_iter = wikitext2_loader(tok, split='train', batch_seqs=CFG['micro_batch_seqs'], seq_len=CFG['seq_len'], infinite=True)
    model.train()

    t0 = time.time()
    losses = []
    grad_norms = []
    for step in range(start, end):
        # Time guard: if we're close to timeout, save and exit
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
        losses.append(loss.item() * CFG['accum_steps'])
        grad_norms.append(gn.item())
        print(f'Step {step}: loss={losses[-1]:.4f}, grad_norm={gn:.4f}, lr={sched.get_last_lr()[0]:.6f}')
        if torch.isnan(torch.tensor(losses[-1])):
            print(f'NaN at step {step}! Abort.')
            sys.exit(1)

    # Save checkpoint at current step
    current_step = start + len(losses)
    next_ckpt = os.path.join(out_dir, f's2_step_{current_step}.pt')
    torch.save({
        'model': model.state_dict(),
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
        'step': current_step,
    }, next_ckpt)
    print(f'Saved checkpoint to {next_ckpt}')

    # Append results
    result_path = os.path.join(out_dir, 's2_results.json')
    if os.path.exists(result_path):
        with open(result_path) as f:
            all_res = json.load(f)
    else:
        all_res = {'losses': [], 'grad_norms': [], 'times': []}
    all_res['losses'].extend(losses)
    all_res['grad_norms'].extend(grad_norms)
    all_res['times'].append(time.time() - t0)
    with open(result_path, 'w') as f:
        json.dump(all_res, f)

    print(f'\nBatch {start}->{current_step} complete. Total time: {time.time()-t0:.1f}s')
    if current_step >= total:
        print('\n=== S2 COMPLETE ===')
        print(f'Step-0 loss: {all_res["losses"][0]:.4f}')
        print(f'Step-99 loss: {all_res["losses"][-1]:.4f}')
        print(f'Loss decreased: {all_res["losses"][-1] < all_res["losses"][0]}')
        print(f'Min loss: {min(all_res["losses"]):.4f} at step {all_res["losses"].index(min(all_res["losses"]))}')
        print(f'Max grad_norm: {max(all_res["grad_norms"]):.4f}')
        print(f'No NaN: {not any(torch.isnan(torch.tensor(l)) for l in all_res["losses"])}')

if __name__ == '__main__':
    main()
