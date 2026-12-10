import csv
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================================
# 1. SETTINGS
# =========================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

seq_len = 128
batch_size = 2

old_sequences = 32
cal_sequences = 32
test_sequences = 64

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 9: RISK VALIDATION ===")
print("GPU:", torch.cuda.get_device_name(0))

# =========================================
# 2. LOAD MODEL AND TOKENIZE DATA
# =========================================

tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path, local_files_only=True
)

model = model.float().to(device)
model.eval()
model.config.use_cache = False

text = Path(data_path).read_text(encoding="utf-8")

encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    verbose=False
)["input_ids"][0]

total = old_sequences + cal_sequences + test_sequences

if encoded.numel() < total * seq_len:
    raise RuntimeError("Not enough dataset tokens")

all_tokens = encoded[:total * seq_len].reshape(
    total, seq_len
)

cal_start = old_sequences
cal_end = cal_start + cal_sequences

datasets = {
    "calibration": all_tokens[cal_start:cal_end],
    "evaluation": all_tokens[cal_end:]
}

print("Calibration:", tuple(datasets["calibration"].shape))
print("Evaluation:", tuple(datasets["evaluation"].shape))

# =========================================
# 3. THREE RISK INDICATORS
# =========================================

def get_risk_scores(x):

    # Sample across batches, tokens and features.
    # Expected x shape: [2, 128, 768].
    sample = x.detach()[:, ::16, ::12].float()

    # FP16 input-rounding disturbance.
    rounded = sample.to(torch.float16).float()

    mean_abs = sample.abs().mean()
    max_abs = sample.abs().max()

    quant_risk = (
        (sample - rounded).abs().mean()
        / (mean_abs + 1e-8)
    )

    magnitude_risk = max_abs / 65504.0

    spread_ratio = max_abs / (mean_abs + 1e-8)

    return {
        "quant_risk": quant_risk,
        "magnitude_risk": magnitude_risk,
        "spread_ratio": spread_ratio
    }

# =========================================
# 4. INSTALL SELECTIVE FP32 WRAPPERS
# =========================================

blocks = model.transformer.h

original = {
    1: blocks[0].mlp.forward,
    2: blocks[1].mlp.forward
}

state = {
    "mode": "AMP",
    "capture": False,
    "risks": {}
}


def make_wrapper(block_number, original_forward):

    def wrapped_forward(*args, **kwargs):

        x = args[0]

        # Record risk only during standard AMP.
        if state["capture"]:
            state["risks"][block_number] = get_risk_scores(x)

        # Promote only the selected MLP.
        if state["mode"] == f"fixed{block_number}":

            new_args = list(args)
            new_args[0] = x.float()

            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                return original_forward(*new_args, **kwargs)

        return original_forward(*args, **kwargs)

    return wrapped_forward


blocks[0].mlp.forward = make_wrapper(1, original[1])
blocks[1].mlp.forward = make_wrapper(2, original[2])

# =========================================
# 5. RUN ONE PRECISION MODE
# =========================================

def forward(x, mode, capture=False):

    state["mode"] = mode
    state["capture"] = capture
    state["risks"] = {}

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(mode != "FP32")
    ):
        logits = model(x, use_cache=False).logits

    # Only next-token prediction positions.
    return logits[:, :-1, :].float()


# =========================================
# 6. METRICS
# =========================================

def rmse(a, b):
    return torch.sqrt(
        torch.mean((a - b).square())
    ).item()


def mean_nll(logits, targets):

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="mean"
    ).item()


# =========================================
# 7. RUN CONTROLLED COMPARISONS
# =========================================

rows = []

with torch.inference_mode():

    for split_name, tokens in datasets.items():

        print("\nProcessing:", split_name)

        for start in range(0, len(tokens), batch_size):

            x = tokens[start:start + batch_size].to(device)
            targets = x[:, 1:]

            # FP32 numerical reference.
            reference = forward(x, "FP32")

            # Standard AMP and risk measurements.
            amp = forward(x, "AMP", capture=True)

            # Read risk scalars after the forward pass.
            scores = {
                block: {
                    key: value.item()
                    for key, value in measurements.items()
                }
                for block, measurements in state["risks"].items()
            }

            amp_error = rmse(amp, reference)
            amp_nll = mean_nll(amp, targets)

            for block_number in [1, 2]:

                # One selective intervention at a time.
                selective = forward(
                    x, f"fixed{block_number}"
                )

                selective_error = rmse(
                    selective, reference
                )

                selective_nll = mean_nll(
                    selective, targets
                )

                row = {
                    "split": split_name,
                    "batch": start // batch_size,
                    "block": block_number,

                    "quant_risk": scores[block_number]["quant_risk"],
                    "magnitude_risk": scores[block_number]["magnitude_risk"],
                    "spread_ratio": scores[block_number]["spread_ratio"],

                    "amp_rmse": amp_error,
                    "selective_rmse": selective_error,
                    "rmse_gain": amp_error - selective_error,

                    "amp_nll": amp_nll,
                    "selective_nll": selective_nll,
                    "nll_gain": amp_nll - selective_nll
                }

                rows.append(row)

            print(
                "Batch", start // batch_size,
                "completed"
            )

# Restore original module implementations.
blocks[0].mlp.forward = original[1]
blocks[1].mlp.forward = original[2]

# =========================================
# 8. SAVE BATCH-LEVEL RESULTS
# =========================================

with open("risk_batch_results.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# =========================================
# 9. SPEARMAN RANK CORRELATION
# =========================================

def ranks(values):

    order = sorted(
        range(len(values)),
        key=lambda i: values[i]
    )

    result = [0.0] * len(values)

    i = 0

    while i < len(order):

        j = i + 1

        while (
            j < len(order)
            and values[order[j]] == values[order[i]]
        ):
            j += 1

        average_rank = (i + j - 1) / 2.0 + 1.0

        for k in range(i, j):
            result[order[k]] = average_rank

        i = j

    return result


def pearson(a, b):

    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)

    da = [v - mean_a for v in a]
    db = [v - mean_b for v in b]

    numerator = sum(x * y for x, y in zip(da, db))

    denominator = math.sqrt(
        sum(x*x for x in da)
        * sum(y*y for y in db)
    )

    if denominator == 0:
        return None

    return numerator / denominator


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def subset(split, block):
    return [
        row for row in rows
        if row["split"] == split
        and row["block"] == block
    ]


# =========================================
# 10. VALIDATE THE RISK INDICATORS
# =========================================

indicators = [
    "quant_risk",
    "magnitude_risk",
    "spread_ratio"
]

summary = []

for block_number in [1, 2]:

    cal = subset("calibration", block_number)
    test = subset("evaluation", block_number)

    print("\n==================================")
    print("BLOCK", block_number)

    correlations = {}

    for indicator in indicators:

        val_rho = spearman(
            [r[indicator] for r in cal],
            [r["rmse_gain"] for r in cal]
        )

        test_rho = spearman(
            [r[indicator] for r in test],
            [r["rmse_gain"] for r in test]
        )

        nll_rho = spearman(
            [r[indicator] for r in test],
            [r["nll_gain"] for r in test]
        )

        correlations[indicator] = val_rho

        print(
            indicator,
            "| Calibration RMSE rho:", val_rho,
            "| Evaluation RMSE rho:", test_rho,
            "| Evaluation NLL rho:", nll_rho
        )

    # Select based ONLY on calibration correlation.
    chosen = max(
        indicators,
        key=lambda name: (
            correlations[name]
            if correlations[name] is not None
            else -999.0
        )
    )

    threshold = statistics.median(
        r[chosen] for r in cal
    )

    high = [
        r for r in test
        if r[chosen] > threshold
    ]

    low = [
        r for r in test
        if r[chosen] <= threshold
    ]

    def average(group, field):
        if not group:
            return None
        return statistics.mean(r[field] for r in group)

    high_rmse = average(high, "rmse_gain")
    low_rmse = average(low, "rmse_gain")

    high_nll = average(high, "nll_gain")
    low_nll = average(low, "nll_gain")

    print("\nSelected indicator:", chosen)
    print("Calibration threshold:", threshold)
    print("High-risk test batches:", len(high))
    print("Low-risk test batches:", len(low))
    print("High-risk mean RMSE gain:", high_rmse)
    print("Low-risk mean RMSE gain:", low_rmse)
    print("High-risk mean NLL gain:", high_nll)
    print("Low-risk mean NLL gain:", low_nll)

    summary.append({
        "block": block_number,
        "selected_indicator": chosen,
        "threshold": threshold,
        "calibration_rho": correlations[chosen],
        "evaluation_rho": spearman(
            [r[chosen] for r in test],
            [r["rmse_gain"] for r in test]
        ),
        "high_count": len(high),
        "low_count": len(low),
        "high_mean_rmse_gain": high_rmse,
        "low_mean_rmse_gain": low_rmse,
        "high_mean_nll_gain": high_nll,
        "low_mean_nll_gain": low_nll
    })

# =========================================
# 11. SAVE SUMMARY
# =========================================

with open("risk_validation_summary.csv", "w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

print("\nEXPERIMENT 9 COMPLETED")
print("Saved risk_batch_results.csv")
print("Saved risk_validation_summary.csv")
