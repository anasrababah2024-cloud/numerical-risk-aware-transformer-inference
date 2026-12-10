import csv
import gc
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ===================================================
# 1. FIXED SETTINGS (NO MORE POLICY CALIBRATION)
# ===================================================
MODEL_PATH = './models/distilgpt2'
DATA_PATH = 'wiki.test.tokens'
DEVICE = 'cuda'

QUALITY_START = 256
QUALITY_SEQUENCES = 128
STRESS_START = 384
STRESS_BATCHES = 4
BENCHMARK_START_TOKEN = 400 * 128

BATCH_SIZES = [1, 2, 4, 8, 16]
SEQUENCE_LENGTHS = [128, 256, 512]
REPEATS = 12
WARMUPS = 3

POLICIES = {
    'FP32': (),
    'AMP': (),
    'KnownB2': ('B2.c_proj',),
    'KnownB3': ('B3.c_proj',),
    'Top2': ('B3.c_proj', 'B2.c_proj'),
}

STRESSES = [
    ('offset', 85.0),
    ('offset', 92.0),
    ('offset', 98.0),
    ('offset', 105.0),
    ('offset', 120.0),
    ('scale', 4.0),
    ('scale', 16.0),
    ('near_constant', 0.001),
]

assert torch.cuda.is_available(), 'CUDA GPU required'

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print('=== EXPERIMENT 15: WORKLOAD SCALING & ROBUSTNESS ===', flush=True)
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('Policies:', POLICIES, flush=True)

# ===================================================
# 2. MODEL AND TOKEN STREAM
# ===================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True
).float().to(DEVICE).eval()

model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, local_files_only=True
)

raw_text = Path(DATA_PATH).read_text(encoding='utf-8')

tokens = tokenizer(
    raw_text,
    return_tensors='pt',
    add_special_tokens=False,
    verbose=False,
)['input_ids'][0]

needed_tokens = max(
    (QUALITY_START + QUALITY_SEQUENCES) * 128,
    (STRESS_START + 2 * STRESS_BATCHES) * 128,
    BENCHMARK_START_TOKEN
    + max(BATCH_SIZES) * max(SEQUENCE_LENGTHS),
)

if tokens.numel() < needed_tokens:
    raise RuntimeError(
        f'Need {needed_tokens} tokens but found {tokens.numel()}'
    )

quality_tokens = tokens[
    QUALITY_START * 128:
    (QUALITY_START + QUALITY_SEQUENCES) * 128
].reshape(QUALITY_SEQUENCES, 128)

stress_tokens = tokens[
    STRESS_START * 128:
    (STRESS_START + 2 * STRESS_BATCHES) * 128
].reshape(2 * STRESS_BATCHES, 128)

# ===================================================
# 3. STATIC FP32 PROJECTION POLICY
# ===================================================

state = {
    'policy': 'AMP',
    'stress_block': None,
    'stress_kind': 'none',
    'stress_value': 0.0,
}

projections = {}

for block_no, block in enumerate(
    model.transformer.h, start=1
):
    projections[f'B{block_no}.c_fc'] = block.mlp.c_fc
    projections[f'B{block_no}.c_proj'] = block.mlp.c_proj

original_forward = {
    name: module.forward
    for name, module in projections.items()
}

def build_wrapper(name, original):

    def wrapper(*args, **kwargs):

        if name in POLICIES[state['policy']]:

            with torch.autocast('cuda', enabled=False):
                return original(
                    args[0].float(),
                    *args[1:],
                    **kwargs
                )

        return original(*args, **kwargs)

    return wrapper


for name, module in projections.items():
    module.forward = build_wrapper(
        name, original_forward[name]
    )

# ===================================================
# 4. OPTIONAL NUMERICAL STRESS HOOKS
# ===================================================

hooks = []

def build_stress_hook(block_no):

    def hook(module, args):

        if state['stress_block'] != block_no:
            return None

        original = args[0].float()

        kind = state['stress_kind']
        value = state['stress_value']

        if kind == 'offset':
            modified = original + value

        elif kind == 'scale':
            modified = original * value

        elif kind == 'near_constant':
            center = original.mean(
                dim=-1, keepdim=True
            )
            modified = (
                center + value * (original - center)
            )

        else:
            raise ValueError(kind)

        return (modified,) + tuple(args[1:])

    return hook


for block_no, block in enumerate(
    model.transformer.h, start=1
):
    hooks.append(
        block.mlp.register_forward_pre_hook(
            build_stress_hook(block_no)
        )
    )

# ===================================================
# 5. INFERENCE FUNCTION
# ===================================================

@torch.inference_mode()
def run(
    x,
    policy,
    stress_block=None,
    stress_kind='none',
    stress_value=0.0,
    float_logits=True
):

    state['policy'] = policy
    state['stress_block'] = stress_block
    state['stress_kind'] = stress_kind
    state['stress_value'] = stress_value

    with torch.autocast(
        'cuda',
        dtype=torch.float16,
        enabled=(policy != 'FP32')
    ):
        output = model(
            x, use_cache=False
        ).logits

    result = output[:, :-1, :]

    # FP32 logits are useful for numerical analysis.
    # Avoid an unnecessary cast during timing.
    return result.float() if float_logits else result


def finite(x):
    return bool(
        torch.isfinite(x).all().item()
    )


def save_csv(filename, rows):

    if not rows:
        raise RuntimeError(
            f'No rows for {filename}'
        )

    with open(filename, 'w', newline='') as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print('Saved', filename, flush=True)

# ===================================================
# 6. ORDINARY-TEXT QUALITY
# ===================================================

print('\n=== NORMAL-TEXT QUALITY ===', flush=True)

quality = {
    name: {
        'loss_total': 0.0,
        'error_sq': 0.0,
        'logit_count': 0,
        'matches': 0,
        'token_count': 0,
        'bad_batches': 0
    }
    for name in POLICIES
}

for offset in range(0, QUALITY_SEQUENCES, 2):

    x = quality_tokens[
        offset:offset + 2
    ].to(DEVICE)

    reference = run(x, 'FP32')

    if not finite(reference):
        raise RuntimeError(
            'Non-finite FP32 quality reference'
        )

    reference_top = reference.argmax(dim=-1)
    labels = x[:, 1:].reshape(-1)

    for policy in POLICIES:

        y = (
            reference
            if policy == 'FP32'
            else run(x, policy)
        )

        row = quality[policy]

        if not finite(y):
            row['bad_batches'] += 1
            continue

        row['loss_total'] += F.cross_entropy(
            y.reshape(-1, y.shape[-1]),
            labels,
            reduction='sum'
        ).item()

        row['error_sq'] += (
            (y - reference).square().sum().item()
        )

        row['logit_count'] += y.numel()

        row['matches'] += (
            (y.argmax(dim=-1) == reference_top)
            .sum().item()
        )

        row['token_count'] += labels.numel()

    if (offset // 2 + 1) % 16 == 0:
        print(
            'Quality batches:',
            offset // 2 + 1,
            '/ 64',
            flush=True
        )

quality_rows = []

for policy, q in quality.items():

    valid = (
        q['bad_batches'] == 0
        and q['token_count'] > 0
    )

    nll = (
        q['loss_total'] / q['token_count']
        if valid
        else float('nan')
    )

    quality_rows.append({
        'policy': policy,
        'bad_batches': q['bad_batches'],
        'ppl': (
            math.exp(nll)
            if valid and nll < 50
            else float('nan')
        ),
        'nll': nll,
        'logit_rmse': (
            math.sqrt(
                q['error_sq'] / q['logit_count']
            )
            if valid
            else float('nan')
        ),
        'top1_agreement': (
            q['matches'] / q['token_count']
            if valid
            else float('nan')
        ),
    })

    print(
        'Quality',
        quality_rows[-1],
        flush=True
    )

save_csv('exp15_quality.csv', quality_rows)

# ===================================================
# 7. ROBUSTNESS UNDER ADDITIONAL STRESSES
# ===================================================

print('\n=== STRESS GENERALIZATION ===', flush=True)

stress_cases = []

for stressed_block in range(1, 7):

    for stress_kind, stress_value in STRESSES:

        for batch_id in range(STRESS_BATCHES):

            x = stress_tokens[
                2 * batch_id:
                2 * batch_id + 2
            ].to(DEVICE)

            result = {}

            for policy in POLICIES:

                y = run(
                    x,
                    policy,
                    stressed_block,
                    stress_kind,
                    stress_value
                )

                result[policy] = finite(y)

            for policy in POLICIES:

                stress_cases.append({
                    'block': stressed_block,
                    'stress_kind': stress_kind,
                    'stress_value': stress_value,
                    'batch': batch_id,
                    'policy': policy,
                    'fp32_finite': result['FP32'],
                    'amp_finite': result['AMP'],
                    'policy_finite': result[policy],
                    'rescued': bool(
                        result['FP32']
                        and not result['AMP']
                        and result[policy]
                    ),
                    'introduced': bool(
                        result['FP32']
                        and result['AMP']
                        and not result[policy]
                    ),
                })

        print(
            'Block', stressed_block,
            '| Stress:', stress_kind,
            stress_value,
            'completed',
            flush=True
        )

save_csv('exp15_stress_cases.csv', stress_cases)

# ===================================================
# 8. ROBUSTNESS SUMMARY
# ===================================================

summary_rows = []

for policy in POLICIES:

    rows = [
        r for r in stress_cases
        if r['policy'] == policy
    ]

    # Exclude cases where full FP32 also fails.
    eligible = [
        r for r in rows
        if r['fp32_finite']
    ]

    record = {
        'policy': policy,
        'total_cases': len(rows),
        'fp32_finite_cases': len(eligible),
        'amp_failed_cases': sum(
            not r['amp_finite']
            for r in eligible
        ),
        'policy_failed_cases': sum(
            not r['policy_finite']
            for r in eligible
        ),
        'rescued_cases': sum(
            r['rescued'] for r in eligible
        ),
        'introduced_failures': sum(
            r['introduced'] for r in eligible
        ),
    }

    summary_rows.append(record)

    print('Stress', record, flush=True)

save_csv('exp15_stress_summary.csv', summary_rows)

# ===================================================
# 9. END-TO-END INFERENCE SCALING AND GPU MEMORY
# ===================================================

print('\n=== WORKLOAD SCALING ===', flush=True)

scaling_rows = []

for seq_len in SEQUENCE_LENGTHS:

    for bs in BATCH_SIZES:

        first = BENCHMARK_START_TOKEN

        x = tokens[
            first:first + bs * seq_len
        ].reshape(bs, seq_len).to(DEVICE)

        times = {
            name: []
            for name in POLICIES
        }

        print(
            'Timing shape:',
            (bs, seq_len),
            flush=True
        )

        try:

            # Warm up each policy.
            for policy in POLICIES:
                for _ in range(WARMUPS):
                    _ = run(
                        x, policy,
                        float_logits=False
                    )

            torch.cuda.synchronize()

            # Alternate policy execution order.
            for repetition in range(REPEATS):

                order = list(POLICIES)

                if repetition % 2:
                    order.reverse()

                for policy in order:

                    torch.cuda.synchronize()

                    start = time.perf_counter()

                    out = run(
                        x, policy,
                        float_logits=False
                    )

                    torch.cuda.synchronize()

                    times[policy].append(
                        (time.perf_counter() - start)
                        * 1000
                    )

                    del out

            # Measure peak allocated GPU memory.
            peak_mb = {}

            for policy in POLICIES:

                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.reset_peak_memory_stats()

                y = run(
                    x, policy,
                    float_logits=False
                )

                torch.cuda.synchronize()

                peak_mb[policy] = (
                    torch.cuda.max_memory_allocated()
                    / (1024 ** 2)
                )

                del y

            amp_median = statistics.median(
                times['AMP']
            )

            fp32_median = statistics.median(
                times['FP32']
            )

            for policy in POLICIES:

                t = times[policy]
                median_ms = statistics.median(t)

                record = {
                    'batch_size': bs,
                    'seq_len': seq_len,
                    'tokens_per_forward': bs * seq_len,
                    'policy': policy,
                    'median_ms': median_ms,
                    'min_ms': min(t),
                    'p90_ms': sorted(t)[
                        int(0.9 * (len(t) - 1))
                    ],
                    'ratio_vs_amp': (
                        median_ms / amp_median
                    ),
                    'speedup_vs_fp32': (
                        fp32_median / median_ms
                    ),
                    'peak_allocated_mib': peak_mb[policy],
                }

                scaling_rows.append(record)

                print(
                    policy,
                    '| Median:',
                    round(median_ms, 3),
                    'ms | Peak:',
                    round(peak_mb[policy], 1),
                    'MiB',
                    flush=True
                )

        except torch.cuda.OutOfMemoryError:

            print(
                'GPU OOM for',
                (bs, seq_len),
                '- skipping this workload',
                flush=True
            )

            gc.collect()
            torch.cuda.empty_cache()

        del x

save_csv('exp15_scaling.csv', scaling_rows)

# ===================================================
# 10. CLEAN UP
# ===================================================

for hook in hooks:
    hook.remove()

for name, module in projections.items():
    module.forward = original_forward[name]

print('\nEXPERIMENT 15 COMPLETED', flush=True)
