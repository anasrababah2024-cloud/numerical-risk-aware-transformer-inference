import csv
import math
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ================================================
# 1. EXPERIMENT SETTINGS
# ================================================

DEVICE = "cuda"
MODEL_PATH = "./models/distilgpt2"
DATA_PATH = "wiki.test.tokens"

SEQ_LEN = 128

# New text regions, after Experiment 15.
CAL_START = 512
CAL_BATCHES = 4

STRESS_START = 544
STRESS_BATCHES = 6

QUALITY_START = 608
QUALITY_SEQUENCES = 128

TIMING_START_TOKEN = 768 * 128

CAL_OFFSETS = [115.0, 120.0, 125.0]

EVAL_STRESSES = [
    ("offset", 95.0),
    ("offset", 105.0),
    ("offset", 115.0),
    ("offset", 120.0),
    ("offset", 130.0),
    ("offset", 150.0),
    ("scale", 16.0),
    ("near_constant", 0.001),
]

TIMING_SHAPES = [
    (2, 128),
    (8, 256),
    (16, 512),
]

assert torch.cuda.is_available(), "CUDA GPU required"

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 16: PRECISION BUDGET ===")
print("GPU:", torch.cuda.get_device_name(0))

# ================================================
# 2. LOAD DISTILGPT-2 AND WIKITEXT
# ================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True
).float().to(DEVICE).eval()

model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

text = Path(DATA_PATH).read_text(encoding="utf-8")

tokens = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    verbose=False
)["input_ids"][0]

required = max(
    (CAL_START + 2 * CAL_BATCHES) * SEQ_LEN,
    (STRESS_START + 2 * STRESS_BATCHES) * SEQ_LEN,
    (QUALITY_START + QUALITY_SEQUENCES) * SEQ_LEN,
    TIMING_START_TOKEN + 16 * 512
)

if tokens.numel() < required:
    raise RuntimeError("Not enough WikiText tokens")

def make_batches(start_sequence, count, batch_size):

    selected = tokens[
        start_sequence * SEQ_LEN:
        (start_sequence + count) * SEQ_LEN
    ].reshape(count, SEQ_LEN)

    return [
        selected[i:i + batch_size].to(DEVICE)
        for i in range(0, count, batch_size)
    ]

cal_batches = make_batches(
    CAL_START, 2 * CAL_BATCHES, 2
)

stress_batches = make_batches(
    STRESS_START, 2 * STRESS_BATCHES, 2
)

quality_batches = make_batches(
    QUALITY_START, QUALITY_SEQUENCES, 4
)

print("Calibration batches:", len(cal_batches))
print("Stress evaluation batches:", len(stress_batches))
print("Quality batches:", len(quality_batches))

# ================================================
# 3. DEFINE FIXED PRECISION POLICIES
# ================================================

BASE = ("B2.c_proj", "B3.c_proj")

POLICIES = {
    "FP32": (),
    "AMP": (),
    "Top2": BASE,
    "Top3_FC": BASE + ("B6.c_fc",),
    "Top3_PROJ": BASE + ("B6.c_proj",),
}

state = {
    "policy": "AMP",
    "stress_block": None,
    "stress_kind": "none",
    "stress_value": 0.0,
}

modules = {}

for block_number, block in enumerate(
    model.transformer.h, start=1
):
    modules[f"B{block_number}.c_fc"] = block.mlp.c_fc
    modules[f"B{block_number}.c_proj"] = block.mlp.c_proj

original_forward = {
    name: module.forward
    for name, module in modules.items()
}

# ================================================
# 4. INSTALL FP32 PROJECTION WRAPPERS
# ================================================

def make_wrapper(name, original):

    def wrapped(*args, **kwargs):

        selected = POLICIES[state["policy"]]

        if name in selected:

            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                return original(
                    args[0].float(),
                    *args[1:],
                    **kwargs
                )

        return original(*args, **kwargs)

    return wrapped


for name, module in modules.items():

    module.forward = make_wrapper(
        name,
        original_forward[name]
    )

# ================================================
# 5. STRESS HOOKS
# ================================================

def make_stress_hook(block_number):

    def hook(module, args):

        if state["stress_block"] != block_number:
            return None

        x = args[0].float()

        kind = state["stress_kind"]
        value = state["stress_value"]

        if kind == "offset":
            modified = x + value

        elif kind == "scale":
            modified = x * value

        elif kind == "near_constant":

            center = x.mean(
                dim=-1,
                keepdim=True
            )

            modified = (
                center + value * (x - center)
            )

        else:
            raise ValueError(kind)

        return (modified,) + tuple(args[1:])

    return hook


hooks = []

for block_number, block in enumerate(
    model.transformer.h, start=1
):

    hooks.append(
        block.mlp.register_forward_pre_hook(
            make_stress_hook(block_number)
        )
    )

# ================================================
# 6. SHARED FORWARD FUNCTION
# ================================================

@torch.inference_mode()
def run(
    x,
    policy,
    stress_block=None,
    stress_kind="none",
    stress_value=0.0,
    float_logits=True
):

    state["policy"] = policy
    state["stress_block"] = stress_block
    state["stress_kind"] = stress_kind
    state["stress_value"] = stress_value

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(policy != "FP32")
    ):

        logits = model(
            x,
            use_cache=False
        ).logits

    result = logits[:, :-1, :]

    return (
        result.float()
        if float_logits
        else result
    )


def finite(x):
    return bool(
        torch.isfinite(x).all().item()
    )


def nonfinite_count(x):
    return int(
        (~torch.isfinite(x)).sum().item()
    )


def save_csv(filename, rows):

    if not rows:
        raise RuntimeError("No rows for " + filename)

    with open(filename, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", filename, flush=True)

# ================================================
# 7. CAPTURE IDENTICAL BLOCK 6 MLP INPUTS
# ================================================

print("\n=== STAGE A: BLOCK 6 DIAGNOSTICS ===")

block6_mlp = model.transformer.h[5].mlp

captured = []

def capture_input(module, args):

    captured.append(
        args[0].detach().float().clone()
    )

capture_hook = block6_mlp.register_forward_pre_hook(
    capture_input
)

for x in cal_batches:
    _ = run(x, "FP32")

capture_hook.remove()

print("Captured Block 6 inputs:", len(captured))

# ================================================
# 8. LOCATE THE FIRST NON-FINITE STAGE
# ================================================

stage_rows = []
first_failures = []

with torch.inference_mode():

    for batch_id, hidden in enumerate(captured):

        # Identical FP32 input for both paths.
        x = hidden + 120.0

        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):

            h32 = block6_mlp.c_fc(x)
            a32 = block6_mlp.act(h32)
            y32 = block6_mlp.c_proj(a32)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            h16 = block6_mlp.c_fc(x)
            a16 = block6_mlp.act(h16)
            y16 = block6_mlp.c_proj(a16)

        fp32_stages = {
            "input": x,
            "c_fc": h32,
            "gelu": a32,
            "c_proj": y32,
        }

        amp_stages = {
            "input": x,
            "c_fc": h16,
            "gelu": a16,
            "c_proj": y16,
        }

        first_failure = "none"

        for stage in ["input", "c_fc", "gelu", "c_proj"]:

            ref = fp32_stages[stage]
            amp = amp_stages[stage]

            n_bad = nonfinite_count(amp)

            if first_failure == "none" and n_bad > 0:
                first_failure = stage

            stage_rows.append({
                "batch": batch_id,
                "stage": stage,
                "fp32_dtype": str(ref.dtype),
                "amp_dtype": str(amp.dtype),
                "fp32_max_abs": ref.abs().max().item(),
                "fp32_above_65504": int(
                    (ref.abs() > 65504).sum().item()
                ),
                "amp_nonfinite": n_bad,
                "amp_nan": int(
                    torch.isnan(amp).sum().item()
                ),
                "amp_posinf": int(
                    torch.isposinf(amp).sum().item()
                ),
                "amp_neginf": int(
                    torch.isneginf(amp).sum().item()
                ),
            })

        first_failures.append(first_failure)

        print(
            "Batch", batch_id,
            "| First failure:", first_failure,
            "| FP32 c_proj maximum:",
            round(y32.abs().max().item(), 2),
            flush=True
        )

save_csv("exp16_stage_diagnostics.csv", stage_rows)

most_common_failure = Counter(
    first_failures
).most_common(1)[0][0]

print("Most common first failure:", most_common_failure)

# ================================================
# 9. CALIBRATE THE THIRD FP32 PROJECTION
# ================================================

print("\n=== STAGE B: CANDIDATE CALIBRATION ===")

candidates = ["Top3_FC", "Top3_PROJ"]

scores = {
    name: {
        "rescues": 0,
        "introduced": 0
    }
    for name in candidates
}

calibration_rows = []

for offset in CAL_OFFSETS:

    for batch_id, x in enumerate(cal_batches):

        result = {}

        for policy in [
            "FP32", "AMP", "Top2",
            "Top3_FC", "Top3_PROJ"
        ]:

            output = run(
                x,
                policy,
                stress_block=6,
                stress_kind="offset",
                stress_value=offset
            )

            result[policy] = finite(output)

        calibration_rows.append({
            "offset": offset,
            "batch": batch_id,
            **{
                name + "_finite": value
                for name, value in result.items()
            }
        })

        if not result["FP32"]:
            continue

        for name in candidates:

            # Rescue relative to Top2.
            if not result["Top2"] and result[name]:
                scores[name]["rescues"] += 1

            # New failure relative to Top2.
            if result["Top2"] and not result[name]:
                scores[name]["introduced"] += 1

save_csv("exp16_calibration.csv", calibration_rows)

for name in candidates:
    print(name, scores[name])

# If the scores tie, prefer the candidate
# matching the isolated first-failure stage.
preferred = (
    "Top3_FC"
    if most_common_failure in ["c_fc", "gelu"]
    else "Top3_PROJ"
)

selected_candidate = max(
    candidates,
    key=lambda name: (
        scores[name]["rescues"],
        -scores[name]["introduced"],
        int(name == preferred)
    )
)

POLICIES["SelectedTop3"] = POLICIES[
    selected_candidate
]

print("\nSELECTED THIRD PROJECTION:", selected_candidate)
print("Selected modules:", POLICIES["SelectedTop3"])

# ================================================
# 10. EVALUATE NUMERICAL ROBUSTNESS
# ================================================

print("\n=== STAGE C1: HELD-OUT STRESS TEST ===")

stress_rows = []

for stressed_block in range(1, 7):

    for kind, value in EVAL_STRESSES:

        for batch_id, x in enumerate(stress_batches):

            results = {}

            for policy in POLICIES:

                output = run(
                    x,
                    policy,
                    stress_block=stressed_block,
                    stress_kind=kind,
                    stress_value=value
                )

                results[policy] = finite(output)

            for policy in POLICIES:

                stress_rows.append({
                    "block": stressed_block,
                    "stress_kind": kind,
                    "stress_value": value,
                    "batch": batch_id,
                    "policy": policy,
                    "fp32_finite": results["FP32"],
                    "amp_finite": results["AMP"],
                    "top2_finite": results["Top2"],
                    "policy_finite": results[policy],
                })

        print(
            "Block", stressed_block,
            "|", kind, value,
            "completed",
            flush=True
        )

save_csv("exp16_stress_cases.csv", stress_rows)

# ================================================
# 11. SUMMARIZE FAILURE PREVENTION
# ================================================

stress_summary = []

for policy in POLICIES:

    group = [
        r for r in stress_rows
        if r["policy"] == policy
        and r["fp32_finite"]
    ]

    amp_failures = sum(
        not r["amp_finite"]
        for r in group
    )

    policy_failures = sum(
        not r["policy_finite"]
        for r in group
    )

    rescued = sum(
        not r["amp_finite"] and r["policy_finite"]
        for r in group
    )

    introduced = sum(
        r["amp_finite"] and not r["policy_finite"]
        for r in group
    )

    record = {
        "policy": policy,
        "eligible_cases": len(group),
        "amp_failures": amp_failures,
        "policy_failures": policy_failures,
        "rescued": rescued,
        "introduced": introduced,
        "failure_rate": (
            policy_failures / len(group)
            if group
            else float("nan")
        )
    }

    stress_summary.append(record)

    print("Stress summary:", record, flush=True)

save_csv("exp16_stress_summary.csv", stress_summary)

# ================================================
# 12. NORMAL-TEXT PERPLEXITY
# ================================================

print("\n=== STAGE C2: LANGUAGE-MODEL QUALITY ===")

quality_stats = {
    policy: {
        "loss_sum": 0.0,
        "squared_error": 0.0,
        "logit_count": 0,
        "matches": 0,
        "token_count": 0,
        "bad_batches": 0
    }
    for policy in POLICIES
}

for batch_id, x in enumerate(quality_batches):

    reference = run(x, "FP32")

    if not finite(reference):
        raise RuntimeError("FP32 quality reference failed")

    targets = x[:, 1:].reshape(-1)
    ref_top = reference.argmax(dim=-1)

    for policy in POLICIES:

        output = (
            reference
            if policy == "FP32"
            else run(x, policy)
        )

        stats = quality_stats[policy]

        if not finite(output):
            stats["bad_batches"] += 1
            continue

        stats["loss_sum"] += F.cross_entropy(
            output.reshape(-1, output.shape[-1]),
            targets,
            reduction="sum"
        ).item()

        stats["squared_error"] += (
            (output - reference).square().sum().item()
        )

        stats["logit_count"] += output.numel()

        stats["matches"] += int(
            (output.argmax(dim=-1) == ref_top)
            .sum().item()
        )

        stats["token_count"] += targets.numel()

    if (batch_id + 1) % 8 == 0:
        print(
            "Quality batches:",
            batch_id + 1,
            "/",
            len(quality_batches),
            flush=True
        )

quality_rows = []

for policy, stats in quality_stats.items():

    complete = (
        stats["bad_batches"] == 0
        and stats["token_count"] > 0
    )

    nll = (
        stats["loss_sum"] / stats["token_count"]
        if complete
        else float("nan")
    )

    record = {
        "policy": policy,
        "bad_batches": stats["bad_batches"],
        "ppl": math.exp(nll) if complete else float("nan"),
        "nll": nll,
        "logit_rmse": (
            math.sqrt(
                stats["squared_error"]
                / stats["logit_count"]
            )
            if complete
            else float("nan")
        ),
        "top1_agreement": (
            stats["matches"] / stats["token_count"]
            if complete
            else float("nan")
        )
    }

    quality_rows.append(record)

    print("Quality:", record, flush=True)

save_csv("exp16_quality.csv", quality_rows)

# ================================================
# 13. GPU TIMING AND MEMORY
# ================================================

print("\n=== STAGE C3: GPU PERFORMANCE ===")

timing_rows = []

for bs, seq_len in TIMING_SHAPES:

    x = tokens[
        TIMING_START_TOKEN:
        TIMING_START_TOKEN + bs * seq_len
    ].reshape(bs, seq_len).to(DEVICE)

    times = {
        policy: []
        for policy in POLICIES
    }

    # Warm up each precision policy.
    for policy in POLICIES:

        for _ in range(5):
            _ = run(
                x,
                policy,
                float_logits=False
            )

    torch.cuda.synchronize()

    # Alternate execution order for fairer timing.
    for repetition in range(30):

        order = list(POLICIES.keys())

        if repetition % 2:
            order.reverse()

        for policy in order:

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            output = run(
                x,
                policy,
                float_logits=False
            )

            torch.cuda.synchronize()

            times[policy].append(
                (time.perf_counter() - t0) * 1000
            )

            del output

    # Measure peak allocated memory.
    peak_memory = {}

    for policy in POLICIES:

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        output = run(
            x,
            policy,
            float_logits=False
        )

        torch.cuda.synchronize()

        peak_memory[policy] = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        del output

    amp_median = statistics.median(times["AMP"])
    fp32_median = statistics.median(times["FP32"])

    for policy in POLICIES:

        median_ms = statistics.median(
            times[policy]
        )

        record = {
            "batch_size": bs,
            "seq_len": seq_len,
            "policy": policy,
            "median_ms": median_ms,
            "min_ms": min(times[policy]),
            "p90_ms": sorted(times[policy])[
                int(0.9 * (len(times[policy]) - 1))
            ],
            "ratio_vs_amp": (
                median_ms / amp_median
            ),
            "speedup_vs_fp32": (
                fp32_median / median_ms
            ),
            "peak_allocated_mib": peak_memory[policy]
        }

        timing_rows.append(record)

        print(
            "Shape:", (bs, seq_len),
            "|", policy,
            "| Median:", round(median_ms, 4), "ms",
            "| Memory:", round(peak_memory[policy], 2),
            "MiB",
            flush=True
        )

save_csv("exp16_timing.csv", timing_rows)

# ================================================
# 14. RESTORE MODEL AND FINISH
# ================================================

for hook in hooks:
    hook.remove()

for name, module in modules.items():
    module.forward = original_forward[name]

print("\nEXPERIMENT 16 COMPLETED")
print("Selected candidate:", selected_candidate)
print("Selected projection set:", POLICIES["SelectedTop3"])
