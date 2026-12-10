import argparse
import csv
import json
import math
import os
import platform
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', required=True, help='Local WikiText text file')
    ap.add_argument('--model', default='distilbert/distilgpt2')
    ap.add_argument('--seq-len', type=int, default=128)
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--output', default='results.csv')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU detected. Run inside a GPU SLURM allocation.')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda'
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device).eval()
    with open(args.text, encoding='utf-8') as f:
        content = f.read()
    ids = tokenizer.encode(content, add_special_tokens=False)
    n = min(args.batches, (len(ids) - 1) // args.seq_len)
    if n < 2:
        raise SystemExit('Not enough text; provide at least two 128-token samples.')
    data = torch.tensor(ids[:n * args.seq_len + 1], dtype=torch.long, device=device)
    batches = [data[i * args.seq_len:i * args.seq_len + 1].unsqueeze(0) for i in range(n)]
    modes = [('fp32', None), ('amp_fp16', torch.float16)]
    if torch.cuda.is_bf16_supported():
        modes.append(('amp_bf16', torch.bfloat16))

    def forward(x, dtype):
        ctx = nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype)
        with torch.no_grad(), ctx:
            logits = model(input_ids=x, use_cache=False).logits.float()
        return logits

    # Same model and token samples for every mode.
    ref_logits = forward(batches[0], None).detach()
    rows = []
    for mode, dtype in modes:
        # Warm up the exact execution mode, before timing or memory measurement.
        for _ in range(3):
            forward(batches[0], dtype)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        total_nll, total_tokens, times = 0.0, 0, []
        for x in batches:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            logits = forward(x, dtype)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
            # Causal next-token prediction: position t predicts token t+1.
            l = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)),
                                x[:, 1:].reshape(-1), reduction='sum')
            total_nll += l.item()
            total_tokens += x.size(1) - 1
        test_logits = forward(batches[0], dtype)
        mean_abs_error = (test_logits - ref_logits).abs().mean().item()
        max_abs_error = (test_logits - ref_logits).abs().max().item()
        ppl = math.exp(total_nll / total_tokens)
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        row = {'mode': mode, 'perplexity': ppl,
               'mean_latency_ms': sum(times) / len(times),
               'peak_allocated_mb': peak_mb,
               'mean_abs_logit_error': mean_abs_error,
               'max_abs_logit_error': max_abs_error,
               'samples': n, 'seq_len': args.seq_len}
        rows.append(row)
        print(row, flush=True)
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'gpu': torch.cuda.get_device_name(0),
                'torch': torch.__version__, 'python': platform.python_version(),
                'model': args.model, 'text': os.path.basename(args.text),
                'note': 'AMP uses FP32 model weights. Peak allocated memory is not total GPU VRAM; profiling excludes model loading.'}
    with open(args.output + '.metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print('Saved', args.output)


if __name__ == '__main__':
    main()
