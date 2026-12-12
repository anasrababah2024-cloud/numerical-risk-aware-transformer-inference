#!/usr/bin/env python3
"""Experiment 21: validate causal attention and protect B1/B6 c_proj.

Restored source compatible with Experiment 22's:
    from exp21_check import Bench, good, bad, rms

Run:
    python -u exp21_check.py --mode smoke
    python -u exp21_check.py --mode full
"""

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2 import modeling_gpt2

MODEL = "./models/distilgpt2"
VALID = "wiki.valid.tokens"
TEST = "wiki.test.tokens"
TOP4 = {2, 3, 5, 6}
EXTRA_ATT_PROJ = {1, 6}
STRESSES = ([('normal', 0.0)]
            + [('offset', float(v)) for v in (30, 60, 90, 120, 150)]
            + [('scale', 16.0)])
POLICIES = ["FP32", "AMP", "REPLAY_AMP", "MLP_TOP4", "SCORE_ALL", "COMBINED",
            "EXTENDED_B1_B6", "EXTENDED_ALL_PROJ", "COMBINED_FULL_ATT"]
SCORES = {"SCORE_ALL", "COMBINED", "EXTENDED_B1_B6", "EXTENDED_ALL_PROJ"}
MLPS = {"MLP_TOP4", "COMBINED", "EXTENDED_B1_B6", "EXTENDED_ALL_PROJ",
        "COMBINED_FULL_ATT"}
FULL_ATT = {"COMBINED_FULL_ATT"}


def good(x):
    return bool(torch.isfinite(x).all().item())


def bad(x):
    return int((~torch.isfinite(x)).sum().item())


def rms(x, y):
    if not good(x) or not good(y):
        return float('nan')
    return ((x.float() - y.float()).square().mean().sqrt().item())


def stat(x):
    finite = torch.isfinite(x)
    max_abs = torch.where(finite, x.float().abs(),
                          torch.zeros_like(x, dtype=torch.float32)).max().item()
    return {"nonfinite": int((~finite).sum().item()),
            "max_finite_abs": float(max_abs), "dtype": str(x.dtype)}


def write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('SAVED', path, len(rows), flush=True)


class Bench:
    """The original Experiment 21 precision-policy testbed."""

    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError('Requires a CUDA GPU node')
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        print('GPU:', torch.cuda.get_device_name(0), 'torch:', torch.__version__, flush=True)
        import transformers
        print('transformers:', transformers.__version__, flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, attn_implementation='eager'
        ).float().cuda().eval()
        self.model.config.use_cache = False
        assert self.model.config._attn_implementation == 'eager'
        assert len(self.model.transformer.h) == 6
        assert not any(b.attn.reorder_and_upcast_attn for b in self.model.transformer.h)
        assert not any(b.attn.is_cross_attention for b in self.model.transformer.h)
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.cached_tokens = {}
        self.state = dict(policy='AMP', target=2, location='attention',
                          kind='normal', amount=0.0, trace=False, check_mask=False)
        self.traces = {}
        self.mask_checks = 0
        self.core_calls = 0
        self.handles = []
        self.old_attns = {}
        self.old_attproj = {}
        self.old_mlpproj = {}
        self.old_eager = modeling_gpt2.eager_attention_forward
        self.install()

    def install(self):
        # Intercept the original attention implementation, retaining model-owned masking.
        modeling_gpt2.eager_attention_forward = self.attention_core
        for number, block in enumerate(self.model.transformer.h, 1):
            self.old_attns[number] = block.attn.forward
            self.old_attproj[number] = block.attn.c_proj.forward
            self.old_mlpproj[number] = block.mlp.c_proj.forward

            def make_stress(i, location):
                def hook(module, args):
                    s = self.state
                    if (s['target'] != i or s['location'] != location or
                            s['kind'] == 'normal'):
                        return None
                    a = args[0]
                    if s['kind'] == 'offset':
                        a = a.float() + s['amount']
                    elif s['kind'] == 'scale':
                        a = a.float() * s['amount']
                    else:
                        raise ValueError(s['kind'])
                    return (a,) + tuple(args[1:])
                return hook

            self.handles.append(block.attn.register_forward_pre_hook(
                make_stress(number, 'attention')))
            self.handles.append(block.mlp.register_forward_pre_hook(
                make_stress(number, 'mlp')))

            def attn_forward(original):
                def wrapper(*a, **kw):
                    if self.state['policy'] in FULL_ATT:
                        with torch.autocast('cuda', enabled=False):
                            return original(a[0].float(), *a[1:], **kw)
                    return original(*a, **kw)
                return wrapper

            block.attn.forward = attn_forward(self.old_attns[number])

            def attn_project(original, i):
                def wrapper(*a, **kw):
                    policy = self.state['policy']
                    enabled = (policy == 'EXTENDED_ALL_PROJ' or
                               (policy == 'EXTENDED_B1_B6' and i in EXTRA_ATT_PROJ))
                    track = (self.state['trace'] and self.state['target'] == i and
                             self.state['location'] == 'attention')
                    if track:
                        self.traces['att_proj_input'] = stat(a[0])
                    if enabled:
                        with torch.autocast('cuda', enabled=False):
                            result = original(a[0].float(), *a[1:], **kw)
                    else:
                        result = original(*a, **kw)
                    if track:
                        self.traces['att_proj_output'] = stat(result)
                    return result
                return wrapper

            block.attn.c_proj.forward = attn_project(self.old_attproj[number], number)

            def mlp_project(original, i):
                def wrapper(*a, **kw):
                    if self.state['policy'] in MLPS and i in TOP4:
                        with torch.autocast('cuda', enabled=False):
                            return original(a[0].float(), *a[1:], **kw)
                    return original(*a, **kw)
                return wrapper

            block.mlp.c_proj.forward = mlp_project(self.old_mlpproj[number], number)

    def attention_core(self, module, query, key, value, attention_mask,
                       scaling=None, dropout=0.0, **kwargs):
        self.core_calls += 1
        policy = self.state['policy']
        if scaling is None:
            scaling = query.size(-1) ** -0.5

        if policy in SCORES:
            with torch.autocast('cuda', enabled=False):
                raw = torch.matmul(query.float(), key.float().transpose(-1, -2))
                scores = raw * scaling
                if attention_mask is not None:
                    scores = scores + attention_mask.float()
                probabilities = F.softmax(scores, dim=-1)
            weights = F.dropout(probabilities.to(value.dtype), p=dropout,
                                training=module.training)
            output = torch.matmul(weights, value).transpose(1, 2)
        elif policy == 'REPLAY_AMP':
            raw = torch.matmul(query, key.transpose(-1, -2))
            scores = raw * scaling
            if attention_mask is not None:
                scores = scores + attention_mask
            probabilities = F.softmax(scores, dim=-1)
            weights = F.dropout(probabilities.to(value.dtype), p=dropout,
                                training=module.training)
            output = torch.matmul(weights, value).transpose(1, 2)
        else:
            output, weights = self.old_eager(
                module, query, key, value, attention_mask,
                scaling=scaling, dropout=dropout, **kwargs)
            raw = None
            scores = None
            probabilities = None

        if self.state['check_mask']:
            if attention_mask is None:
                raise RuntimeError('Missing causal attention mask')
            if query.shape[-2] != key.shape[-2]:
                raise RuntimeError('Mask test expects uncached attention')
            if not good(weights):
                raise RuntimeError('Normal attention probabilities not finite')
            length = weights.shape[-1]
            forbidden = torch.triu(torch.ones(length, length,
                                              device=weights.device,
                                              dtype=torch.bool), diagonal=1)
            leakage = weights[..., forbidden].abs().max().item()
            if leakage > 1e-7:
                raise RuntimeError(f'Causal masking failed: {leakage}')
            self.mask_checks += 1

        if (self.state['trace'] and module.layer_idx + 1 == self.state['target']
                and self.state['location'] == 'attention'):
            self.traces['q'] = stat(query)
            self.traces['k'] = stat(key)
            self.traces['v'] = stat(value)
            self.traces['att_probs'] = stat(weights)
            self.traces['att_context'] = stat(output)
            if raw is not None:
                self.traces['qk_raw'] = stat(raw)
                self.traces['masked_scores'] = stat(scores)
                self.traces['softmax_before_cast'] = stat(probabilities)
        return output, weights

    def batches(self, filename, start, count, batch=2, length=128):
        if filename not in self.cached_tokens:
            text = Path(filename).read_text(encoding='utf-8')
            self.cached_tokens[filename] = self.tok(
                text, return_tensors='pt', add_special_tokens=False,
                verbose=False)['input_ids'][0]
        tokens = self.cached_tokens[filename]
        n = count * batch * length
        if tokens.numel() < start + n:
            raise RuntimeError(f'Not enough tokens in {filename}')
        return list(tokens[start:start + n].reshape(count, batch, length).cuda())

    @torch.inference_mode()
    def run(self, tokens, policy, target=2, location='attention', kind='normal',
            amount=0.0, trace=False, check_mask=False):
        self.state.update(policy=policy, target=target, location=location,
                          kind=kind, amount=amount, trace=trace, check_mask=check_mask)
        self.traces = {}
        self.mask_checks = 0
        before = self.core_calls
        with torch.autocast('cuda', dtype=torch.float16, enabled=(policy != 'FP32')):
            y = self.model(tokens, use_cache=False, return_dict=True).logits
        calls = self.core_calls - before
        if calls != 6:
            raise RuntimeError(f'Expected 6 eager attention calls; got {calls}')
        if check_mask and self.mask_checks != 6:
            raise RuntimeError('Not all six masks were checked')
        return y, dict(self.traces)

    def validate(self, tokens):
        for kind, amount in [('normal', 0.0), ('offset', 60.0)]:
            a, _ = self.run(tokens, 'AMP', 2, 'attention', kind, amount,
                            check_mask=(kind == 'normal'))
            b, _ = self.run(tokens, 'REPLAY_AMP', 2, 'attention', kind, amount,
                            check_mask=(kind == 'normal'))
            if good(a) != good(b):
                raise RuntimeError('AMP replay finiteness mismatch')
            if good(a):
                diff = (a.float() - b.float()).abs().max().item()
                print('Replay maximum difference:', kind, diff, flush=True)
                if not torch.allclose(a.float(), b.float(), atol=1e-4, rtol=1e-4):
                    raise RuntimeError('AMP replay disagrees with original')
            print('Replay passed:', kind, amount, flush=True)
        for policy in ['SCORE_ALL', 'COMBINED', 'EXTENDED_B1_B6',
                       'EXTENDED_ALL_PROJ', 'COMBINED_FULL_ATT']:
            y, _ = self.run(tokens, policy, check_mask=True)
            if not good(y):
                raise RuntimeError(f'Normal {policy} logits non-finite')
            print('Causal mask passed:', policy, '(6 blocks)', flush=True)

    def close(self):
        modeling_gpt2.eager_attention_forward = self.old_eager
        for handle in self.handles:
            handle.remove()
        for i, block in enumerate(self.model.transformer.h, 1):
            block.attn.forward = self.old_attns[i]
            block.attn.c_proj.forward = self.old_attproj[i]
            block.mlp.c_proj.forward = self.old_mlpproj[i]


def robustness(t, mode, out):
    if mode == 'smoke':
        specs = [('smoke', TEST, 64000, 1, [1, 2, 6],
                  [('offset', 60.0), ('offset', 120.0), ('offset', 150.0)])]
    else:
        specs = [('calibration', VALID, 12000, 3, range(1, 7), STRESSES),
                 ('evaluation', TEST, 64000, 4, range(1, 7), STRESSES)]
    results = []
    diagnostics = []
    for split, filename, start, num_batches, blocks, stresses in specs:
        data = t.batches(filename, start, num_batches)
        for location in ['attention', 'mlp']:
            for block in blocks:
                print('RUN', split, location, block, flush=True)
                for kind, amount in stresses:
                    for batch_id, x in enumerate(data):
                        ref, _ = t.run(x, 'FP32', block, location, kind, amount)
                        amp, _ = t.run(x, 'AMP', block, location, kind, amount)
                        if not good(ref):
                            raise RuntimeError('FP32 reference non-finite')
                        for policy in POLICIES:
                            if policy == 'FP32':
                                y, trace = ref, {}
                            elif policy == 'AMP':
                                y, trace = amp, {}
                            else:
                                y, trace = t.run(
                                    x, policy, block, location, kind, amount,
                                    trace=(policy in {'COMBINED', 'EXTENDED_B1_B6'}
                                           and location == 'attention'))
                            results.append(dict(
                                split=split, location=location, block=block,
                                kind=kind, amount=amount, batch=batch_id,
                                policy=policy, amp_finite=int(good(amp)),
                                finite=int(good(y)), nonfinite_logits=bad(y),
                                rescued=int(not good(amp) and good(y)),
                                introduced=int(good(amp) and not good(y)),
                                rmse_vs_fp32=rms(y, ref)))
                            if trace:
                                rec = dict(split=split, location=location,
                                           block=block, kind=kind, amount=amount,
                                           batch=batch_id, policy=policy,
                                           policy_finite=int(good(y)))
                                for stage, info in trace.items():
                                    rec[stage + '_bad'] = info['nonfinite']
                                    rec[stage + '_max'] = info['max_finite_abs']
                                diagnostics.append(rec)
                            if policy not in ('FP32', 'AMP'):
                                del y
                        del ref, amp
        write(out / 'exp21_cases.csv', results)
        write(out / 'exp21_stages.csv', diagnostics)
    summary = []
    for split in sorted(set(r['split'] for r in results)):
        for location in ['attention', 'mlp']:
            for policy in POLICIES:
                group = [r for r in results if r['split'] == split and
                         r['location'] == location and r['policy'] == policy]
                errors = [r['rmse_vs_fp32'] for r in group
                          if math.isfinite(r['rmse_vs_fp32'])]
                summary.append(dict(
                    split=split, location=location, policy=policy,
                    cases=len(group),
                    amp_failures=sum(1 - r['amp_finite'] for r in group),
                    failures=sum(1 - r['finite'] for r in group),
                    rescued=sum(r['rescued'] for r in group),
                    introduced=sum(r['introduced'] for r in group),
                    finite_rmse_mean=(statistics.mean(errors) if errors else float('nan')),
                    rmse_cases=len(errors)))
    write(out / 'exp21_summary.csv', summary)
    for row in summary:
        print('SUMMARY', row, flush=True)


def quality(t, out):
    data = t.batches(TEST, 0, 32, batch=8, length=128)
    totals = {p: dict(loss=0.0, tokens=0, sqerr=0.0, elements=0,
                      matches=0, predictions=0, nonfinite_batches=0)
              for p in POLICIES}
    for index, x in enumerate(data):
        ref, _ = t.run(x, 'FP32')
        targets = x[:, 1:]
        for policy in POLICIES:
            y = ref if policy == 'FP32' else t.run(x, policy)[0]
            values = totals[policy]
            if not good(y):
                values['nonfinite_batches'] += 1
                continue
            logits = y[:, :-1, :].float()
            values['loss'] += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                reduction='sum').item()
            values['tokens'] += targets.numel()
            values['sqerr'] += (y.float() - ref.float()).square().sum().item()
            values['elements'] += y.numel()
            values['matches'] += (logits.argmax(-1) ==
                                   ref[:, :-1, :].argmax(-1)).sum().item()
            values['predictions'] += targets.numel()
        if (index + 1) % 8 == 0:
            print('Quality batches', index + 1, 'of', len(data), flush=True)
    rows = []
    for policy, v in totals.items():
        rows.append(dict(
            policy=policy, targets=v['tokens'],
            nonfinite_batches=v['nonfinite_batches'],
            perplexity=(math.exp(v['loss'] / v['tokens']) if v['tokens'] else float('nan')),
            logit_rmse=(math.sqrt(v['sqerr'] / v['elements']) if v['elements'] else float('nan')),
            top1_agreement=(v['matches'] / v['predictions'] if v['predictions'] else float('nan'))))
    write(out / 'exp21_quality.csv', rows)
    for row in rows:
        print('QUALITY', row, flush=True)


def timing(t, out, warmup, repeats):
    rows = []
    for batch, length in [(2, 128), (16, 512)]:
        x = t.batches(TEST, 64000, 1, batch=batch, length=length)[0]
        for policy in POLICIES:
            for _ in range(warmup):
                t.run(x, policy)
            torch.cuda.synchronize()
            samples = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y, _ = t.run(x, policy)
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - start) * 1000)
                del y
            torch.cuda.reset_peak_memory_stats()
            y, _ = t.run(x, policy)
            torch.cuda.synchronize()
            row = dict(workload=f'{batch}x{length}', policy=policy,
                       median_ms=statistics.median(samples),
                       mean_ms=statistics.mean(samples),
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 1048576,
                       normal_finite=int(good(y)), repeats=repeats, warmup=warmup)
            rows.append(row)
            print('TIMING', row, flush=True)
        write(out / 'exp21_timing.csv', rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--outdir', default='exp21_results')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    bench = Bench()
    try:
        bench.validate(bench.batches(TEST, 64000, 1)[0])
        robustness(bench, args.mode, out)
        if args.mode == 'full':
            quality(bench, out)
            timing(bench, out, args.warmup, args.repeats)
    finally:
        bench.close()
    print('EXPERIMENT 21', args.mode.upper(), 'COMPLETED', flush=True)


if __name__ == '__main__':
    main()
