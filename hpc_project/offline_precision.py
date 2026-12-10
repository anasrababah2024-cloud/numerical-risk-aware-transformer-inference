import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# =====================================================
# 1. SETTINGS
# =====================================================

DEVICE = "cuda"
MODEL_PATH = "./models/distilgpt2"
DATA_PATH = "wiki.test.tokens"

SEQ_LEN = 128
BATCH_SIZE = 2

# Avoid sequences already used in earlier experiments.
START_SEQUENCE = 128

CAL_SEQUENCES = 32
EVAL_SEQUENCES = 64

CAL_STRESS_BATCHES = 2
EVAL_STRESS_BATCHES = 2

CAL_OFFSET = 100.0
EVAL_OFFSETS = [95.0, 100.0, 110.0]

BUDGETS = [1, 2, 4, 6]

assert torch.cuda.is_available(), "CUDA GPU required"

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 14: OFFLINE SENSITIVITY-GUIDED PRECISION ===")
print("GPU:", torch.cuda.get_device_name(0))

# =====================================================
# 2. LOAD THE MODEL AND TEXT
# =====================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, local_files_only=True
)

model = model.float().to(DEVICE)
model.eval()
model.config.use_cache = False

text = Path(DATA_PATH).read_text(encoding="utf-8")

tokens = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    verbose=False
)["input_ids"][0]

end_sequence = (
    START_SEQUENCE + CAL_SEQUENCES + EVAL_SEQUENCES
)

if tokens.numel() < end_sequence * SEQ_LEN:
    raise RuntimeError("Not enough dataset tokens")

sequences = tokens[:end_sequence * SEQ_LEN].reshape(
    end_sequence, SEQ_LEN
)

cal_sequences = sequences[
    START_SEQUENCE:START_SEQUENCE + CAL_SEQUENCES
]

eval_sequences = sequences[
    START_SEQUENCE + CAL_SEQUENCES:end_sequence
]

def batches(data):
    return [
        data[i:i + BATCH_SIZE].to(DEVICE)
        for i in range(0, len(data), BATCH_SIZE)
    ]

cal_batches = batches(cal_sequences)
eval_batches = batches(eval_sequences)

print(
    "Calibration:",
    tuple(cal_sequences.shape),
    len(cal_batches),
    "batches"
)

print(
    "Evaluation:",
    tuple(eval_sequences.shape),
    len(eval_batches),
    "batches"
)

# =====================================================
# 3. IDENTIFY ALL 12 MLP PROJECTIONS
# =====================================================

modules = {}

for block_index, block in enumerate(
    model.transformer.h, start=1
):
    modules[f"B{block_index}.c_fc"] = block.mlp.c_fc
    modules[f"B{block_index}.c_proj"] = block.mlp.c_proj

names = list(modules.keys())

# Save the original forward functions.
original_forward = {
    name: module.forward
    for name, module in modules.items()
}

state = {
    "protected": frozenset(),
    "stress_block": None,
    "offset": 0.0
}

# =====================================================
# 4. INSTALL STATIC PRECISION WRAPPERS
# =====================================================

def make_projection_wrapper(name, old_forward):

    def wrapped_forward(*args, **kwargs):

        if name in state["protected"]:

            # This projection executes in FP32.
            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                return old_forward(
                    args[0].float(),
                    *args[1:],
                    **kwargs
                )

        # All unprotected projections follow
        # the surrounding AMP policy.
        return old_forward(*args, **kwargs)

    return wrapped_forward


for name, module in modules.items():
    module.forward = make_projection_wrapper(
        name, original_forward[name]
    )

# =====================================================
# 5. OPTIONAL STRESS INJECTION
# =====================================================

# Stress is used for numerical-robustness tests,
# not during ordinary language-model evaluation.

handles = []

def make_stress_hook(block_number):

    def hook(module, args):

        if state["stress_block"] == block_number:

            return (
                args[0].float() + state["offset"],
            ) + tuple(args[1:])

        return None

    return hook


for index, block in enumerate(
    model.transformer.h, start=1
):

    handle = block.mlp.register_forward_pre_hook(
        make_stress_hook(index)
    )

    handles.append(handle)

# =====================================================
# 6. ONE FUNCTION FOR ALL PRECISION POLICIES
# =====================================================

def run(
    x,
    protected=(),
    full_fp32=False,
    stress_block=None,
    offset=0.0
):

    state["protected"] = frozenset(protected)
    state["stress_block"] = stress_block
    state["offset"] = offset

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=not full_fp32
    ):

        logits = model(
            x, use_cache=False
        ).logits

    # Predict the next token.
    return logits[:, :-1, :].float()

# =====================================================
# 7. METRICS
# =====================================================

def is_finite(x):
    return bool(torch.isfinite(x).all().item())


def mse(a, b):
    return (a - b).square().mean().item()


def mean_nll(logits, x):

    targets = x[:, 1:]

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="mean"
    ).item()

# =====================================================
# 8. CALIBRATION: NORMAL-DATA SENSITIVITY
# =====================================================

profile = {
    name: {
        "mse_gain": 0.0,
        "nll_gain": 0.0,
        "rescues": 0,
        "introduced": 0
    }
    for name in names
}

with torch.inference_mode():

    print("\n=== NORMAL-DATA CALIBRATION ===")

    for index, x in enumerate(cal_batches):

        reference = run(x, full_fp32=True)
        amp = run(x)

        if not is_finite(reference) or not is_finite(amp):
            raise RuntimeError(
                "Unexpected non-finite calibration output"
            )

        amp_mse = mse(amp, reference)
        amp_nll = mean_nll(amp, x)

        # Protect exactly ONE projection each time.
        for name in names:

            selected = run(
                x, protected=[name]
            )

            profile[name]["mse_gain"] += (
                amp_mse - mse(selected, reference)
            )

            profile[name]["nll_gain"] += (
                amp_nll - mean_nll(selected, x)
            )

            del selected

        print(
            "Calibration batch",
            index + 1,
            "/",
            len(cal_batches)
        )

    # Average over calibration batches.
    for name in names:

        profile[name]["mse_gain"] /= len(cal_batches)
        profile[name]["nll_gain"] /= len(cal_batches)

# =====================================================
# 9. CALIBRATION: NUMERICAL FAILURE RESCUE
# =====================================================

with torch.inference_mode():

    print("\n=== STRESS RESCUE CALIBRATION ===")

    for stressed_block in range(1, 7):

        failed = 0

        for x in cal_batches[:CAL_STRESS_BATCHES]:

            reference = run(
                x,
                full_fp32=True,
                stress_block=stressed_block,
                offset=CAL_OFFSET
            )

            # Only assess cases with a finite
            # full-FP32 numerical reference.
            if not is_finite(reference):

                print(
                    "FP32 also failed in block",
                    stressed_block,
                    "- skipping"
                )

                continue

            amp = run(
                x,
                stress_block=stressed_block,
                offset=CAL_OFFSET
            )

            amp_failed = not is_finite(amp)
            failed += int(amp_failed)

            for name in names:

                selected = run(
                    x,
                    protected=[name],
                    stress_block=stressed_block,
                    offset=CAL_OFFSET
                )

                selected_failed = not is_finite(selected)

                # Did this FP32 projection
                # prevent a failure?
                if amp_failed and not selected_failed:
                    profile[name]["rescues"] += 1

                # Did it introduce a failure?
                if not amp_failed and selected_failed:
                    profile[name]["introduced"] += 1

        print(
            "Stressed block:",
            stressed_block,
            "| AMP failures:",
            failed,
            "/",
            CAL_STRESS_BATCHES
        )

# =====================================================
# 10. RANK PROJECTIONS USING CALIBRATION ONLY
# =====================================================

# Priority:
# 1. More rescued failures
# 2. Fewer introduced failures
# 3. Greater improvement in normal-data MSE

ranking = sorted(
    names,
    key=lambda name: (
        profile[name]["rescues"],
        -profile[name]["introduced"],
        profile[name]["mse_gain"]
    ),
    reverse=True
)

print("\n=== OFFLINE PROJECTION RANKING ===")

ranking_rows = []

for position, name in enumerate(ranking, start=1):

    row = {
        "rank": position,
        "module": name,
        **profile[name]
    }

    ranking_rows.append(row)

    print(
        position,
        name,
        "| Rescues:", row["rescues"],
        "| MSE gain:", round(row["mse_gain"], 8),
        "| NLL gain:", round(row["nll_gain"], 8)
    )

with open(
    "exp14_ranking.csv", "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(ranking_rows[0])
    )

    writer.writeheader()
    writer.writerows(ranking_rows)

# =====================================================
# 11. DEFINE THE FINAL FIXED PRECISION POLICIES
# =====================================================

policies = [
    ("FP32", (), True),
    ("AMP", (), False),

    # Hand-selected baseline from Experiment 11.
    ("KnownB2", ("B2.c_proj",), False),

    # Simple fixed-budget baseline.
    ("First2", tuple(names[:2]), False)
]

for budget in BUDGETS:

    policies.append((
        f"Top{budget}",
        tuple(ranking[:budget]),
        False
    ))

print("\n=== PRECISION POLICIES ===")

for name, selected, is_fp32 in policies:

    print(
        name,
        ":",
        "All FP32"
        if is_fp32
        else (", ".join(selected) or "AMP only")
    )

# =====================================================
# 12. NORMAL-TEXT EVALUATION
# =====================================================

quality = {
    name: {
        "loss_sum": 0.0,
        "mse_sum": 0.0,
        "matches": 0,
        "tokens": 0,
        "finite_batches": 0
    }
    for name, _, _ in policies
}

with torch.inference_mode():

    print("\n=== NORMAL-TEXT EVALUATION ===")

    for batch_number, x in enumerate(eval_batches):

        reference = run(x, full_fp32=True)

        ref_top = reference.argmax(dim=-1)
        n_tokens = ref_top.numel()

        for policy_name, selected, is_fp32 in policies:

            output = (
                reference
                if is_fp32
                else run(x, protected=selected)
            )

            if not is_finite(output):

                print(
                    "WARNING: non-finite normal output:",
                    policy_name,
                    batch_number
                )

                continue

            row = quality[policy_name]

            row["loss_sum"] += (
                mean_nll(output, x) * n_tokens
            )

            row["mse_sum"] += (
                mse(output, reference) * n_tokens
            )

            row["matches"] += int(
                (output.argmax(-1) == ref_top).sum().item()
            )

            row["tokens"] += n_tokens
            row["finite_batches"] += 1

        print(
            "Evaluation batch",
            batch_number + 1,
            "/",
            len(eval_batches)
        )

# =====================================================
# 13. SAVE MODEL-QUALITY COMPARISON
# =====================================================

quality_rows = []

for policy_name, selected, is_fp32 in policies:

    row = quality[policy_name]

    complete = (
        row["finite_batches"] == len(eval_batches)
    )

    if row["tokens"]:

        avg_nll = row["loss_sum"] / row["tokens"]
        avg_mse = row["mse_sum"] / row["tokens"]

    else:

        avg_nll = float("nan")
        avg_mse = float("nan")

    record = {
        "policy": policy_name,
        "protected_count": len(selected),
        "protected_modules": ";".join(selected),
        "finite_batches": row["finite_batches"],
        "nll": avg_nll if complete else float("nan"),
        "ppl": (
            math.exp(avg_nll)
            if complete and avg_nll < 50
            else float("nan")
        ),
        "logit_rmse_vs_fp32": (
            math.sqrt(avg_mse)
            if complete
            else float("nan")
        ),
        "top1_agreement": (
            row["matches"] / row["tokens"]
            if complete
            else float("nan")
        )
    }

    quality_rows.append(record)

    print(
        policy_name,
        "| PPL:", round(record["ppl"], 5),
        "| RMSE:", round(
            record["logit_rmse_vs_fp32"], 6
        ),
        "| Agreement:", round(
            record["top1_agreement"], 6
        )
    )

with open(
    "exp14_quality.csv", "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(quality_rows[0])
    )

    writer.writeheader()
    writer.writerows(quality_rows)

# =====================================================
# 14. HELD-OUT STRESS EVALUATION
# =====================================================

stress_records = []

with torch.inference_mode():

    print("\n=== STRESS EVALUATION ===")

    for offset in EVAL_OFFSETS:

        for stressed_block in range(1, 7):

            for batch_number, x in enumerate(
                eval_batches[:EVAL_STRESS_BATCHES]
            ):

                for policy_name, selected, is_fp32 in policies:

                    output = run(
                        x,
                        protected=selected,
                        full_fp32=is_fp32,
                        stress_block=stressed_block,
                        offset=offset
                    )

                    nonfinite = int(
                        (~torch.isfinite(output)).sum().item()
                    )

                    stress_records.append({
                        "offset": offset,
                        "stress_block": stressed_block,
                        "batch": batch_number,
                        "policy": policy_name,
                        "finite": nonfinite == 0,
                        "nonfinite_logits": nonfinite
                    })

            print(
                "Offset:", offset,
                "| Stressed block:", stressed_block,
                "completed"
            )

with open(
    "exp14_stress.csv", "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(stress_records[0])
    )

    writer.writeheader()
    writer.writerows(stress_records)

# =====================================================
# 15. STRESS FAILURE SUMMARY
# =====================================================

stress_summary = []

for policy_name, selected, is_fp32 in policies:

    records = [
        row for row in stress_records
        if row["policy"] == policy_name
    ]

    failures = sum(
        not row["finite"]
        for row in records
    )

    stress_summary.append({
        "policy": policy_name,
        "protected_count": len(selected),
        "cases": len(records),
        "failed_cases": failures,
        "failure_rate": failures / len(records)
    })

    print(
        policy_name,
        "| Failing stress cases:",
        failures,
        "/",
        len(records)
    )

with open(
    "exp14_stress_summary.csv", "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(stress_summary[0])
    )

    writer.writeheader()
    writer.writerows(stress_summary)

# =====================================================
# 16. MEASURE END-TO-END INFERENCE TIME
# =====================================================

print("\n=== END-TO-END INFERENCE TIMING ===")

x_timing = eval_batches[0]

latencies = {
    name: []
    for name, _, _ in policies
}

with torch.inference_mode():

    # GPU warmup for every precision policy.
    for policy_name, selected, is_fp32 in policies:

        for _ in range(6):

            _ = run(
                x_timing,
                protected=selected,
                full_fp32=is_fp32
            )

    torch.cuda.synchronize()

    # Alternate order to reduce timing bias.
    for repeat in range(40):

        order = (
            policies
            if repeat % 2 == 0
            else list(reversed(policies))
        )

        for policy_name, selected, is_fp32 in order:

            torch.cuda.synchronize()

            start = time.perf_counter()

            output = run(
                x_timing,
                protected=selected,
                full_fp32=is_fp32
            )

            torch.cuda.synchronize()

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            latencies[policy_name].append(elapsed_ms)

# =====================================================
# 17. SAVE TIMING RESULTS
# =====================================================

amp_median = statistics.median(latencies["AMP"])
fp32_median = statistics.median(latencies["FP32"])

timing_rows = []

for policy_name, selected, is_fp32 in policies:

    times = latencies[policy_name]

    median_ms = statistics.median(times)

    timing_rows.append({
        "policy": policy_name,
        "protected_count": len(selected),
        "median_ms": median_ms,
        "p90_ms": sorted(times)[
            int(0.9 * (len(times) - 1))
        ],
        "ratio_vs_amp": median_ms / amp_median,
        "speedup_vs_fp32": fp32_median / median_ms
    })

    print(
        policy_name,
        "| Median:", round(median_ms, 4),
        "ms | Ratio vs AMP:",
        round(median_ms / amp_median, 3)
    )

with open(
    "exp14_timing.csv", "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(timing_rows[0])
    )

    writer.writeheader()
    writer.writerows(timing_rows)

# =====================================================
# 18. RESTORE ORIGINAL MODULES
# =====================================================

for handle in handles:
    handle.remove()

for name, module in modules.items():
    module.forward = original_forward[name]

print("\nEXPERIMENT 14 COMPLETED")
print("Saved exp14_ranking.csv")
print("Saved exp14_quality.csv")
print("Saved exp14_stress.csv")
print("Saved exp14_stress_summary.csv")
print("Saved exp14_timing.csv")
