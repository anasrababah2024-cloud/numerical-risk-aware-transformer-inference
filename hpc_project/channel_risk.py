import csv
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==========================================
# 1. SETTINGS
# ==========================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

seq_len = 128
batch_size = 2
batches_per_split = 6
start_sequence = 64

fp16_limit = 65504.0
threshold = 0.95 * fp16_limit

stresses = [
    "normal",
    "scale4",
    "scale16",
    "offset100",
    "near_constant"
]

methods = [
    "global",
    "channel",
    "token_channel"
]

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 13: CHANNEL-AWARE RISK ===")
print("GPU:", torch.cuda.get_device_name(0))
print("Threshold:", threshold)

# ==========================================
# 2. LOAD MODEL AND TEXT
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path, local_files_only=True
)

model = model.float().to(device)
model.eval()
model.config.use_cache = False

mlp = model.transformer.h[1].mlp

text = Path(data_path).read_text(encoding="utf-8")

encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    verbose=False
)["input_ids"][0]

total_batches = 2 * batches_per_split
total_sequences = total_batches * batch_size
end_sequence = start_sequence + total_sequences

required_tokens = end_sequence * seq_len

if encoded.numel() < required_tokens:
    raise RuntimeError("Not enough dataset tokens")

sequences = encoded[:required_tokens].reshape(
    end_sequence, seq_len
)[start_sequence:end_sequence]

# ==========================================
# 3. CAPTURE REAL FP32 MLP INPUTS
# ==========================================

captured = []

def capture_input(module, args):
    captured.append(
        args[0].detach().float().clone()
    )

hook = mlp.register_forward_pre_hook(capture_input)

with torch.inference_mode():

    for start in range(0, len(sequences), batch_size):

        x = sequences[start:start + batch_size].to(device)
        _ = model(x, use_cache=False)

hook.remove()

print("Captured batches:", len(captured))

# ==========================================
# 4. PRECOMPUTE PROJECTION WEIGHT STATISTICS
# ==========================================

# GPT-2 Conv1D weight shape:
# [input_features, output_features]
#
# Use FP16-rounded weights for the detector.

W = mlp.c_proj.weight.detach().half().float()
b = mlp.c_proj.bias.detach().half().float()

# L_j = sum_i |W_ij|
L = W.abs().sum(dim=0)

# S_j = sum_i W_ij
S = W.sum(dim=0)

global_L = L.max()
global_bias = b.abs().max()

print("Weight shape:", tuple(W.shape))
print("Max weight L1:", global_L.item())

# ==========================================
# 5. DEFINE STRESS CONDITIONS
# ==========================================

def apply_stress(x, stress):

    if stress == "normal":
        return x.clone()

    if stress == "scale4":
        return 4.0 * x

    if stress == "scale16":
        return 16.0 * x

    if stress == "offset100":
        return x + 100.0

    if stress == "near_constant":
        center = x.mean(dim=-1, keepdim=True)
        return center + 0.001 * (x - center)

    raise ValueError(stress)

# ==========================================
# 6. PREPARE GELU ACTIVATIONS
# ==========================================

def prepare_activation(x):

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        h = mlp.c_fc(x)
        a = mlp.act(h)

    return a

# ==========================================
# 7. DETECTOR A: ORIGINAL GLOBAL BOUND
# ==========================================

def global_bound(a):

    max_a = a.float().abs().max()

    return (
        max_a * global_L + global_bias
    )

# ==========================================
# 8. DETECTOR B: CHANNEL-AWARE BOUND
# ==========================================

def channel_bound(a):

    a32 = a.float()

    # One mean across entire activation tensor.
    mu = a32.mean()

    # Maximum deviation from the global mean.
    D = (a32 - mu).abs().max()

    # Preserve output-channel-specific statistics.
    per_channel = (
        (mu * S + b).abs()
        + D * L
    )

    return per_channel.max()

# ==========================================
# 9. DETECTOR C: TOKEN-CHANNEL-AWARE BOUND
# ==========================================

def token_channel_bound(a):

    a32 = a.float()

    # Each token gets its own mean.
    # Input:  [2, 128, 3072]
    # Mean:   [2, 128, 1]
    mu = a32.mean(dim=-1, keepdim=True)

    # Each token gets its own max deviation.
    D = (a32 - mu).abs().amax(
        dim=-1, keepdim=True
    )

    # Per-token, per-output-channel bound.
    # Broadcasting produces:
    # [2, 128, 768]
    bound = (
        (mu * S + b).abs()
        + D * L
    )

    return bound.max()

detectors = {
    "global": global_bound,
    "channel": channel_bound,
    "token_channel": token_channel_bound
}

# ==========================================
# 10. PROJECTION METHODS
# ==========================================

def project_amp(a):

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):
        return mlp.c_proj(a)


def project_fp32(a):

    with torch.autocast(
        device_type="cuda",
        enabled=False
    ):
        return mlp.c_proj(a.float())


def count_nonfinite(x):
    return int(
        (~torch.isfinite(x)).sum().item()
    )

# ==========================================
# 11. RUN ALL STRESS CASES
# ==========================================

rows = []
benchmark_activations = {}

with torch.inference_mode():

    for batch_index, original_x in enumerate(captured):

        split = (
            "calibration"
            if batch_index < batches_per_split
            else "evaluation"
        )

        for stress in stresses:

            x = apply_stress(original_x, stress)

            # Identical activation for every
            # precision and detector comparison.
            a = prepare_activation(x)

            # Actual FP16 output.
            amp_output = project_amp(a)

            # FP32 numerical reference.
            fp32_output = project_fp32(a)

            actual_failure = (
                count_nonfinite(amp_output) > 0
            )

            fp32_finite = bool(
                torch.isfinite(fp32_output).all().item()
            )

            if not fp32_finite:
                raise RuntimeError(
                    "FP32 reference became non-finite"
                )

            # Run each detector.
            for method in methods:

                bound = detectors[method](a)
                bound_value = bound.item()

                promote = bound_value > threshold

                # Simulate the adaptive decision.
                adaptive_output = (
                    project_fp32(a)
                    if promote
                    else amp_output
                )

                remaining_nonfinite = count_nonfinite(
                    adaptive_output
                )

                rows.append({
                    "split": split,
                    "batch": batch_index,
                    "stress": stress,
                    "method": method,

                    "bound": bound_value,
                    "risk_ratio": bound_value / fp16_limit,

                    "actual_failure": actual_failure,
                    "promote": promote,
                    "remaining_nonfinite": remaining_nonfinite,

                    "amp_nonfinite": count_nonfinite(
                        amp_output
                    ),

                    "fp32_max_abs": fp32_output.abs().max().item()
                })

            if batch_index == batches_per_split:
                if stress in ["normal", "offset100"]:
                    benchmark_activations[stress] = a.detach().clone()

            print(
                "Split:", split,
                "| Batch:", batch_index,
                "| Stress:", stress,
                "| AMP failure:", actual_failure
            )

# ==========================================
# 12. SAVE DETAILED RESULTS
# ==========================================

with open(
    "channel_risk_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# ==========================================
# 13. DETECTION STATISTICS
# ==========================================

summary_rows = []

print("\n=== DETECTION SUMMARY ===")

for split in ["calibration", "evaluation"]:

    print("\nSPLIT:", split)

    for method in methods:

        group = [
            r for r in rows
            if r["split"] == split
            and r["method"] == method
        ]

        TP = FP = TN = FN = 0
        remaining = 0

        for r in group:

            predicted = r["promote"]
            actual = r["actual_failure"]

            if predicted and actual:
                TP += 1
            elif predicted and not actual:
                FP += 1
            elif not predicted and actual:
                FN += 1
            else:
                TN += 1

            remaining += r["remaining_nonfinite"]

        sensitivity = (
            TP / (TP + FN)
            if TP + FN > 0 else float("nan")
        )

        specificity = (
            TN / (TN + FP)
            if TN + FP > 0 else float("nan")
        )

        promotion_rate = (
            (TP + FP) / len(group)
        )

        summary_rows.append({
            "split": split,
            "method": method,
            "TP": TP,
            "FP": FP,
            "TN": TN,
            "FN": FN,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "promotion_rate": promotion_rate,
            "remaining_nonfinite": remaining
        })

        print(
            method,
            "| TP:", TP,
            "| FP:", FP,
            "| TN:", TN,
            "| FN:", FN,
            "| Promotions:", round(promotion_rate, 3),
            "| Remaining nonfinite:", remaining
        )

with open(
    "channel_risk_summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)

# ==========================================
# 14. GPU TIMING WITH CUDA EVENTS
# ==========================================

def gpu_time_ms(fn, repeats=100):

    # Warm up GPU kernels.
    for _ in range(10):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    measurements = []

    for _ in range(repeats):

        start.record()
        fn()
        end.record()

        end.synchronize()

        measurements.append(
            start.elapsed_time(end)
        )

    return statistics.median(measurements)

# ==========================================
# 15. END-TO-END CONTROLLER TIMING
# ==========================================

def controller(a, detector):

    bound = detector(a)

    # GPU-to-CPU synchronization.
    if bound.item() > threshold:
        return project_fp32(a)

    return project_amp(a)


def wall_time_ms(fn, repeats=40):

    for _ in range(10):
        fn()

    torch.cuda.synchronize()

    measurements = []

    for _ in range(repeats):

        t0 = time.perf_counter()

        fn()
        torch.cuda.synchronize()

        measurements.append(
            (time.perf_counter() - t0) * 1000
        )

    return statistics.median(measurements)

# ==========================================
# 16. BENCHMARK EACH METHOD
# ==========================================

timing_rows = []

print("\n=== PERFORMANCE COMPARISON ===")

with torch.inference_mode():

    for stress, a in benchmark_activations.items():

        print("\nStress:", stress)

        amp_gpu = gpu_time_ms(
            lambda: project_amp(a)
        )

        fp32_gpu = gpu_time_ms(
            lambda: project_fp32(a)
        )

        amp_wall = wall_time_ms(
            lambda: project_amp(a)
        )

        fp32_wall = wall_time_ms(
            lambda: project_fp32(a)
        )

        print("AMP GPU kernel path:", round(amp_gpu, 5), "ms")
        print("FP32 GPU kernel path:", round(fp32_gpu, 5), "ms")
        print("AMP wall:", round(amp_wall, 5), "ms")
        print("FP32 wall:", round(fp32_wall, 5), "ms")

        for method in methods:

            detector = detectors[method]

            detector_gpu = gpu_time_ms(
                lambda: detector(a)
            )

            controlled_wall = wall_time_ms(
                lambda: controller(a, detector)
            )

            overhead_ratio = (
                controlled_wall / amp_wall
            )

            print(
                method,
                "| Detector GPU:",
                round(detector_gpu, 5),
                "| Controller wall:",
                round(controlled_wall, 5),
                "| Ratio vs AMP:",
                round(overhead_ratio, 3)
            )

            timing_rows.append({
                "stress": stress,
                "method": method,
                "amp_gpu_ms": amp_gpu,
                "fp32_gpu_ms": fp32_gpu,
                "amp_wall_ms": amp_wall,
                "fp32_wall_ms": fp32_wall,
                "detector_gpu_ms": detector_gpu,
                "controller_wall_ms": controlled_wall,
                "ratio_vs_amp": overhead_ratio
            })

with open(
    "channel_risk_timing.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(timing_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(timing_rows)

print("\nEXPERIMENT 13 COMPLETED")
print("Saved channel_risk_results.csv")
print("Saved channel_risk_summary.csv")
print("Saved channel_risk_timing.csv")
