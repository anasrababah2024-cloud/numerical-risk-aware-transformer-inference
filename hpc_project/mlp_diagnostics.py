import csv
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
num_batches = 6
start_sequence = 64

stresses = ["normal", "scale16", "offset100"]

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 11: MLP DIAGNOSTICS ===")
print("GPU:", torch.cuda.get_device_name(0))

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

end_sequence = start_sequence + num_batches * batch_size
required = end_sequence * seq_len

if encoded.numel() < required:
    raise RuntimeError("Not enough dataset tokens")

sequences = encoded[:required].reshape(
    end_sequence, seq_len
)[start_sequence:end_sequence]

print("MLP:", type(mlp).__name__)
print("Input sequence shape:", tuple(sequences.shape))

# ==========================================
# 3. CAPTURE IDENTICAL FP32 MLP INPUTS
# ==========================================

captured_inputs = []

def capture_input(module, args):

    # Capture the input to Block 2's MLP.
    hidden_states = args[0]
    captured_inputs.append(
        hidden_states.detach().float().clone()
    )

handle = mlp.register_forward_pre_hook(capture_input)

with torch.inference_mode():

    for start in range(0, len(sequences), batch_size):

        x = sequences[
            start:start + batch_size
        ].to(device)

        # Entire transformer runs in FP32 here.
        _ = model(x, use_cache=False)

handle.remove()

print("Captured FP32 batches:", len(captured_inputs))
print("First input shape:", tuple(captured_inputs[0].shape))

# ==========================================
# 4. APPLY CONTROLLED STRESS
# ==========================================

def apply_stress(x, stress):

    if stress == "normal":
        return x.clone()

    if stress == "scale16":
        return x * 16.0

    if stress == "offset100":
        return x + 100.0

    raise ValueError(stress)

# ==========================================
# 5. DESCRIBE A TENSOR
# ==========================================

def describe_tensor(x):

    finite_mask = torch.isfinite(x)
    finite_values = x[finite_mask]

    if finite_values.numel() > 0:
        max_finite = finite_values.float().abs().max().item()
    else:
        max_finite = float("nan")

    return {
        "dtype": str(x.dtype),
        "total": x.numel(),
        "nan_count": int(torch.isnan(x).sum().item()),
        "posinf_count": int(torch.isposinf(x).sum().item()),
        "neginf_count": int(torch.isneginf(x).sum().item()),
        "max_finite_abs": max_finite
    }

# ==========================================
# 6. EXECUTE EACH MLP STAGE SEPARATELY
# ==========================================

def run_mlp_stages(x, use_amp):

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            # Stage 1: First linear projection.
            h = mlp.c_fc(x)

            # Stage 2: GELU activation.
            a = mlp.act(h)

            # Stage 3: Second linear projection.
            y = mlp.c_proj(a)

    return {
        "input": x,
        "c_fc": h,
        "gelu": a,
        "c_proj": y
    }

# ==========================================
# 7. RUN THE EXPERIMENT
# ==========================================

rows = []

for stress in stresses:

    print("\n====================================")
    print("Stress condition:", stress)

    for batch_index, original_input in enumerate(captured_inputs):

        # Both modes receive this EXACT same tensor.
        x = apply_stress(original_input, stress)

        fp32 = run_mlp_stages(x, use_amp=False)
        amp = run_mlp_stages(x, use_amp=True)

        first_failure = "none"

        for stage in ["input", "c_fc", "gelu", "c_proj"]:

            fp32_stats = describe_tensor(fp32[stage])
            amp_stats = describe_tensor(amp[stage])

            fp32_finite = (
                fp32_stats["nan_count"] == 0
                and fp32_stats["posinf_count"] == 0
                and fp32_stats["neginf_count"] == 0
            )

            amp_finite = (
                amp_stats["nan_count"] == 0
                and amp_stats["posinf_count"] == 0
                and amp_stats["neginf_count"] == 0
            )

            if (
                first_failure == "none"
                and not amp_finite
            ):
                first_failure = stage

            # Did the FP32 stage output exceed FP16 range?
            fp32_exceed_count = int(
                (fp32[stage].abs() > 65504).sum().item()
            )

            rows.append({
                "stress": stress,
                "batch": batch_index,
                "stage": stage,
                "fp32_dtype": fp32_stats["dtype"],
                "amp_dtype": amp_stats["dtype"],
                "fp32_finite": fp32_finite,
                "amp_finite": amp_finite,
                "fp32_max_abs": fp32_stats["max_finite_abs"],
                "amp_max_finite_abs": amp_stats["max_finite_abs"],
                "fp32_above_65504": fp32_exceed_count,
                "amp_nan_count": amp_stats["nan_count"],
                "amp_posinf_count": amp_stats["posinf_count"],
                "amp_neginf_count": amp_stats["neginf_count"]
            })

        print(
            "Batch:", batch_index,
            "| First AMP failure:", first_failure
        )

# ==========================================
# 8. SAVE RESULTS
# ==========================================

with open(
    "mlp_diagnostics.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# ==========================================
# 9. PRINT A COMPACT SUMMARY
# ==========================================

print("\n=== NUMERICAL STAGE SUMMARY ===")

for stress in stresses:

    for stage in ["input", "c_fc", "gelu", "c_proj"]:

        group = [
            row for row in rows
            if row["stress"] == stress
            and row["stage"] == stage
        ]

        failing_batches = sum(
            not row["amp_finite"]
            for row in group
        )

        largest_fp32 = max(
            row["fp32_max_abs"]
            for row in group
        )

        print(
            "Stress:", stress,
            "| Stage:", stage,
            "| AMP failing batches:", failing_batches,
            "| Largest FP32 magnitude:",
            round(largest_fp32, 4)
        )

print("\nEXPERIMENT 11 COMPLETED")
print("Results saved to mlp_diagnostics.csv")
