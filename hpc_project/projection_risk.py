import csv
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

seq_len = 128
batch_size = 2
num_batches = 6
start_sequence = 64

fp16_limit = 65504.0
safety_factor = 0.95
threshold = fp16_limit * safety_factor

stresses = [
    "normal",
    "scale4",
    "scale16",
    "offset100",
    "near_constant"
]

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 12: PROJECTION RISK ===")
print("GPU:", torch.cuda.get_device_name(0))
print("FP16 limit:", fp16_limit)
print("Decision threshold:", threshold)

# ==========================================
# 2. LOAD MODEL AND DATA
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

end_sequence = start_sequence + num_batches * batch_size
required = end_sequence * seq_len

if encoded.numel() < required:
    raise RuntimeError("Not enough dataset tokens")

sequences = encoded[:required].reshape(
    end_sequence, seq_len
)[start_sequence:end_sequence]

# ==========================================
# 3. CAPTURE IDENTICAL FP32 MLP INPUTS
# ==========================================

captured_inputs = []

def capture_input(module, args):
    captured_inputs.append(
        args[0].detach().float().clone()
    )

handle = mlp.register_forward_pre_hook(capture_input)

with torch.inference_mode():

    for start in range(0, len(sequences), batch_size):

        x = sequences[
            start:start + batch_size
        ].to(device)

        _ = model(x, use_cache=False)

handle.remove()

print("Captured batches:", len(captured_inputs))

# ==========================================
# 4. PRECOMPUTE WEIGHT STATISTICS
# ==========================================

# GPT-2 Conv1D projection weight shape:
# [input_features, output_features]
#
# Use FP16-rounded weights to approximate
# the effective weights used under AMP.

W = mlp.c_proj.weight.detach().half().float()
b = mlp.c_proj.bias.detach().half().float()

column_l1 = W.abs().sum(dim=0)
column_sum = W.sum(dim=0)

max_column_l1 = column_l1.max()
max_signed_sum = column_sum.abs().max()
max_bias = b.abs().max()

print("Projection weight shape:", tuple(W.shape))
print("Maximum column L1:", max_column_l1.item())
print("Maximum signed column sum:", max_signed_sum.item())
print("Maximum absolute bias:", max_bias.item())

# ==========================================
# 5. STRESS CONDITIONS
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
# 6. RUN FIRST PROJECTION AND GELU
# ==========================================

def prepare_activation(x):

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            h = mlp.c_fc(x)
            a = mlp.act(h)

    # This is the actual activation entering c_proj
    # under our isolated AMP execution.
    return a

# ==========================================
# 7. TWO OVERFLOW-RISK ESTIMATORS
# ==========================================

def calculate_bounds(a):

    a32 = a.float()

    # Basic infinity-norm bound
    max_abs = a32.abs().max()

    basic_bound = (
        max_abs * max_column_l1
        + max_bias
    )

    # Mean-centered bound
    mean = a32.mean(dim=-1, keepdim=True)
    deviation = a32 - mean

    max_mean = mean.abs().max()
    max_deviation = deviation.abs().max()

    centered_bound = (
        max_mean * max_signed_sum
        + max_deviation * max_column_l1
        + max_bias
    )

    return basic_bound, centered_bound

# ==========================================
# 8. RUN PROJECTION IN FP16 OR FP32
# ==========================================

def project_amp(a):

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            return mlp.c_proj(a)


def project_fp32(a):

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):
            return mlp.c_proj(a.float())

# ==========================================
# 9. NUMERICAL METRICS
# ==========================================

def number_nonfinite(x):
    return int((~torch.isfinite(x)).sum().item())


def max_finite(x):
    finite = x[torch.isfinite(x)]

    if finite.numel() == 0:
        return float("nan")

    return finite.float().abs().max().item()


def safe_rmse(test, reference):

    if not bool(torch.isfinite(test).all().item()):
        return float("nan")

    return torch.sqrt(
        ((test.float() - reference.float()) ** 2).mean()
    ).item()

# ==========================================
# 10. RUN CONTROLLED TESTS
# ==========================================

rows = []
saved_activations = {}

print("\n=== OVERFLOW DETECTION ===")

for stress in stresses:

    for batch_index, original_x in enumerate(captured_inputs):

        x = apply_stress(original_x, stress)

        # Same intermediate activation for both
        # the AMP and protected projection.
        a = prepare_activation(x)

        basic, centered = calculate_bounds(a)

        # Decision made before c_proj.
        basic_value = basic.item()
        centered_value = centered.item()

        basic_flag = basic_value > threshold
        centered_flag = centered_value > threshold

        # FP32 projection with identical input.
        ref = project_fp32(a)

        # Standard AMP projection.
        amp = project_amp(a)

        # Adaptive using basic bound.
        basic_output = (
            project_fp32(a)
            if basic_flag
            else project_amp(a)
        )

        # Adaptive using centered bound.
        centered_output = (
            project_fp32(a)
            if centered_flag
            else project_amp(a)
        )

        amp_failures = number_nonfinite(amp)

        rows.append({
            "stress": stress,
            "batch": batch_index,
            "basic_bound": basic_value,
            "centered_bound": centered_value,
            "basic_risk_ratio": basic_value / fp16_limit,
            "centered_risk_ratio": centered_value / fp16_limit,
            "basic_promote": basic_flag,
            "centered_promote": centered_flag,
            "fp32_max_output": max_finite(ref),
            "fp32_exceed_count": int(
                (ref.abs() > fp16_limit).sum().item()
            ),
            "amp_nonfinite": amp_failures,
            "basic_nonfinite": number_nonfinite(basic_output),
            "centered_nonfinite": number_nonfinite(centered_output),
            "amp_rmse": safe_rmse(amp, ref),
            "basic_rmse": safe_rmse(basic_output, ref),
            "centered_rmse": safe_rmse(centered_output, ref)
        })

        # Save one example for runtime benchmarking.
        if batch_index == 0:
            saved_activations[stress] = a.detach().clone()

        print(
            "Stress:", stress,
            "| Batch:", batch_index,
            "| Basic:", basic_flag,
            "| Centered:", centered_flag,
            "| AMP nonfinite:", amp_failures
        )

# ==========================================
# 11. SAVE PER-BATCH RESULTS
# ==========================================

with open(
    "projection_risk_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# ==========================================
# 12. COMPUTE DETECTION STATISTICS
# ==========================================

print("\n=== DETECTOR SUMMARY ===")

for method in ["basic", "centered"]:

    tp = fp = tn = fn = 0
    remaining_failures = 0

    for row in rows:

        actual_failure = row["amp_nonfinite"] > 0
        predicted = row[f"{method}_promote"]

        if predicted and actual_failure:
            tp += 1
        elif predicted and not actual_failure:
            fp += 1
        elif not predicted and actual_failure:
            fn += 1
        else:
            tn += 1

        remaining_failures += row[f"{method}_nonfinite"]

    print("\nMethod:", method)
    print("True positives:", tp)
    print("False positives:", fp)
    print("True negatives:", tn)
    print("False negatives:", fn)
    print("Remaining nonfinite values:", remaining_failures)

# ==========================================
# 13. MEASURE PROJECTION AND DETECTOR COST
# ==========================================

print("\n=== PERFORMANCE DIAGNOSTICS ===")

def measure_ms(function, repeats=30):

    # Warm-up
    for _ in range(5):
        function()

    torch.cuda.synchronize()

    times = []

    for _ in range(repeats):

        start = time.perf_counter()

        function()

        torch.cuda.synchronize()

        times.append(
            (time.perf_counter() - start) * 1000.0
        )

    return statistics.median(times)


timing_rows = []

for stress in ["normal", "offset100"]:

    a = saved_activations[stress]

    def amp_only():
        return project_amp(a)

    def fp32_only():
        return project_fp32(a)

    def detector_only():
        return calculate_bounds(a)

    def basic_controller():

        basic, _ = calculate_bounds(a)

        if basic.item() > threshold:
            return project_fp32(a)

        return project_amp(a)

    amp_ms = measure_ms(amp_only)
    fp32_ms = measure_ms(fp32_only)
    detector_ms = measure_ms(detector_only)
    controller_ms = measure_ms(basic_controller)

    print("\nStress:", stress)
    print("AMP projection (ms):", round(amp_ms, 4))
    print("FP32 projection (ms):", round(fp32_ms, 4))
    print("Detector (ms):", round(detector_ms, 4))
    print("Basic controller (ms):", round(controller_ms, 4))

    timing_rows.append({
        "stress": stress,
        "amp_projection_ms": amp_ms,
        "fp32_projection_ms": fp32_ms,
        "detector_ms": detector_ms,
        "basic_controller_ms": controller_ms
    })

with open(
    "projection_risk_timing.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file, fieldnames=list(timing_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(timing_rows)

print("\nEXPERIMENT 12 COMPLETED")
print("Saved projection_risk_results.csv")
print("Saved projection_risk_timing.csv")
