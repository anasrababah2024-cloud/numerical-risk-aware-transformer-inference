import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================
# 1. SETTINGS
# ============================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

seq_len = 128
batch_size = 2

old_sequences = 32
validation_sequences = 32
test_sequences = 64

sample_elements = 1024

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 8: ADAPTIVE PRECISION ===")
print("GPU:", torch.cuda.get_device_name(0))

# ============================================
# 2. LOAD MODEL AND DATA
# ============================================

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

total_sequences = (
    old_sequences
    + validation_sequences
    + test_sequences
)

needed = total_sequences * seq_len

if encoded.numel() < needed:
    raise RuntimeError("Not enough dataset tokens")

all_tokens = encoded[:needed].reshape(
    total_sequences, seq_len
)

val_start = old_sequences
val_end = val_start + validation_sequences

validation_tokens = all_tokens[val_start:val_end]

test_tokens = all_tokens[val_end:]

print("Validation shape:", tuple(validation_tokens.shape))
print("Test shape:", tuple(test_tokens.shape))

# ============================================
# 3. RISK INDICATOR
# ============================================

def calculate_risk(x):

    # Use a small, deterministic activation sample.
    sample = x.detach().reshape(-1)[:sample_elements].float()

    # Simulate FP16 input conversion.
    rounded = sample.to(torch.float16).float()

    difference = (sample - rounded).abs().mean()
    magnitude = sample.abs().mean()

    risk = difference / (magnitude + 1e-8)

    # Transfers one scalar from GPU to CPU.
    # This synchronization has a performance cost.
    return risk.item()


# ============================================
# 4. PRECISION CONTROLLER
# ============================================

state = {
    "mode": "AMP",
    "checks": 0,
    "promotions": 0,
    "thresholds50": {},
    "thresholds75": {},
    "calibration_scores": {1: [], 2: []}
}

blocks = model.transformer.h

# Protect only MLPs in blocks 1 and 2.
original_forwards = {
    1: blocks[0].mlp.forward,
    2: blocks[1].mlp.forward
}


def make_controlled_forward(block_number, original_forward):

    def controlled_forward(*args, **kwargs):

        mode = state["mode"]
        promote = False

        if mode == "fixed1" and block_number == 1:
            promote = True

        elif mode == "fixed2" and block_number == 2:
            promote = True

        elif mode == "fixed_both":
            promote = True

        elif mode in [
            "calibration",
            "shadow",
            "adaptive50",
            "adaptive75"
        ]:

            # The first positional argument is hidden_states.
            x = args[0]

            risk = calculate_risk(x)
            state["checks"] += 1

            if mode == "calibration":
                state["calibration_scores"][block_number].append(risk)

            elif mode == "adaptive50":
                promote = (
                    risk > state["thresholds50"][block_number]
                )

            elif mode == "adaptive75":
                promote = (
                    risk > state["thresholds75"][block_number]
                )

        if promote:

            state["promotions"] += 1

            new_args = list(args)
            new_args[0] = new_args[0].float()

            # Disable AMP for only this selected MLP.
            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                return original_forward(*new_args, **kwargs)

        # Otherwise use the ordinary model implementation.
        return original_forward(*args, **kwargs)

    return controlled_forward


blocks[0].mlp.forward = make_controlled_forward(
    1, original_forwards[1]
)

blocks[1].mlp.forward = make_controlled_forward(
    2, original_forwards[2]
)

# ============================================
# 5. HELPER: SET EXECUTION MODE
# ============================================

def set_mode(mode):

    state["mode"] = mode
    state["checks"] = 0
    state["promotions"] = 0


def forward_model(x, use_amp):

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=use_amp
    ):
        return model(x, use_cache=False).logits


# ============================================
# 6. CALIBRATE ON VALIDATION DATA
# ============================================

print("\nCalibrating risk thresholds...")

set_mode("calibration")

with torch.inference_mode():

    for i in range(0, len(validation_tokens), batch_size):

        x = validation_tokens[i:i + batch_size].to(device)
        _ = forward_model(x, use_amp=True)

for block_number in [1, 2]:

    scores = sorted(
        state["calibration_scores"][block_number]
    )

    n = len(scores)

    threshold50 = statistics.median(scores)
    threshold75 = scores[int(0.75 * (n - 1))]

    state["thresholds50"][block_number] = threshold50
    state["thresholds75"][block_number] = threshold75

    print(
        "Block", block_number,
        "| Samples:", n,
        "| Median:", threshold50,
        "| 75th percentile:", threshold75,
        "| Minimum:", min(scores),
        "| Maximum:", max(scores)
    )

# ============================================
# 7. EVALUATE QUALITY
# ============================================

def evaluate(mode, reference_predictions=None):

    set_mode(mode)

    total_loss = 0.0
    total_tokens = 0

    correct_agreements = 0
    compared_predictions = 0

    saved_predictions = []

    use_amp = mode != "FP32"

    with torch.inference_mode():

        for i in range(0, len(test_tokens), batch_size):

            x = test_tokens[i:i + batch_size].to(device)

            logits = forward_model(x, use_amp)

            predictions = logits[:, :-1, :].float()
            targets = x[:, 1:]

            loss = F.cross_entropy(
                predictions.reshape(-1, predictions.size(-1)),
                targets.reshape(-1),
                reduction="sum"
            )

            total_loss += loss.item()
            total_tokens += targets.numel()

            predicted = predictions.argmax(dim=-1).cpu()

            if reference_predictions is None:
                saved_predictions.append(predicted)
            else:
                reference = reference_predictions[i // batch_size]

                correct_agreements += (
                    predicted == reference
                ).sum().item()

                compared_predictions += reference.numel()

    perplexity = math.exp(total_loss / total_tokens)

    agreement = (
        1.0 if reference_predictions is None
        else correct_agreements / compared_predictions
    )

    checks = state["checks"]
    promotions = state["promotions"]

    promotion_rate = (
        promotions / checks if checks > 0 else None
    )

    return (
        perplexity,
        agreement,
        saved_predictions,
        checks,
        promotions,
        promotion_rate
    )

# ============================================
# 8. BENCHMARK MODEL-ONLY LATENCY
# ============================================

# Use a fixed subset of test batches for timing.
timing_inputs = [
    test_tokens[i:i + batch_size].to(device)
    for i in range(0, 32, batch_size)
]


def benchmark(mode):

    set_mode(mode)

    use_amp = mode != "FP32"

    with torch.inference_mode():

        # Warm-up
        for _ in range(3):
            _ = forward_model(timing_inputs[0], use_amp)

        torch.cuda.synchronize()

        trial_times = []

        for _ in range(5):

            start = time.perf_counter()

            for x in timing_inputs:
                _ = forward_model(x, use_amp)

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            ms_per_batch = (
                1000.0 * elapsed / len(timing_inputs)
            )

            trial_times.append(ms_per_batch)

    return statistics.median(trial_times)


# ============================================
# 9. RUN ALL STRATEGIES
# ============================================

modes = [
    "FP32",
    "AMP",
    "fixed1",
    "fixed2",
    "fixed_both",
    "shadow",
    "adaptive50",
    "adaptive75"
]

results = []

print("\nRunning FP32 reference...")

reference_ppl, _, reference_predictions, _, _, _ = evaluate(
    "FP32"
)

print("Reference perplexity:", reference_ppl)

for mode in modes:

    print("\n================================")
    print("Testing:", mode)

    if mode == "FP32":
        ppl = reference_ppl
        agreement = 1.0
        checks = 0
        promotions = 0
        promotion_rate = None
    else:
        (
            ppl,
            agreement,
            _,
            checks,
            promotions,
            promotion_rate
        ) = evaluate(mode, reference_predictions)

    latency = benchmark(mode)

    print("Perplexity:", round(ppl, 6))
    print("PPL minus FP32:", round(ppl - reference_ppl, 6))
    print("Prediction agreement:", round(agreement, 6))
    print("Risk checks:", checks)
    print("FP32 promotions:", promotions)
    print("Promotion rate:", promotion_rate)
    print("Model latency (ms/batch):", round(latency, 4))

    results.append([
        mode,
        ppl,
        ppl - reference_ppl,
        agreement,
        checks,
        promotions,
        promotion_rate,
        latency
    ])

# ============================================
# 10. RESTORE ORIGINAL MODEL
# ============================================

blocks[0].mlp.forward = original_forwards[1]
blocks[1].mlp.forward = original_forwards[2]

# ============================================
# 11. SAVE RESULTS
# ============================================

with open(
    "adaptive_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "mode",
        "perplexity",
        "ppl_minus_fp32",
        "top1_agreement",
        "risk_checks",
        "fp32_promotions",
        "promotion_rate",
        "model_ms_per_batch"
    ])

    writer.writerows(results)

print("\nEXPERIMENT 8 COMPLETED")
print("Results saved to adaptive_results.csv")
