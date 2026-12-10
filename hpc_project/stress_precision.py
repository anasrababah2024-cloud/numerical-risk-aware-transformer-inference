import csv
from pathlib import Path

import torch
import torch.nn.functional as F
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

blocks_to_test = [1, 2]

stresses = [
    "normal",
    "scale4",
    "scale16",
    "offset100",
    "near_constant"
]

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 10: NUMERICAL STRESS ===")
print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True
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

end_sequence = start_sequence + num_batches * batch_size

required = end_sequence * seq_len

if encoded.numel() < required:
    raise RuntimeError("Not enough dataset tokens")

all_sequences = encoded[:required].reshape(
    end_sequence, seq_len
)

sequences = all_sequences[start_sequence:end_sequence]

print("Input shape:", tuple(sequences.shape))

# ==========================================
# 3. DEFINE NUMERICAL STRESS CONDITIONS
# ==========================================

def perturb(x, stress):

    if stress == "normal":
        return x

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
# 4. COMPUTE NUMERICAL-RISK INDICATORS
# ==========================================

def indicators(x):

    # Sample across batch, tokens and features
    sample = x.detach()[:, ::16, ::12].float()

    quantized = sample.half().float()

    mean_abs = sample.abs().mean()
    maximum = sample.abs().max()

    quant_risk = (
        (sample - quantized).abs().mean()
        / (mean_abs + 1e-8)
    )

    magnitude_risk = maximum / 65504.0

    spread_ratio = maximum / (mean_abs + 1e-8)

    return {
        "quant_risk": quant_risk.item(),
        "magnitude_risk": magnitude_risk.item(),
        "spread_ratio": spread_ratio.item()
    }

# ==========================================
# 5. DEFINE NUMERICAL METRICS
# ==========================================

def safe_rmse(a, b):

    if not bool(torch.isfinite(a).all().item()):
        return float("nan")

    if not bool(torch.isfinite(b).all().item()):
        return float("nan")

    difference = a.float() - b.float()

    return torch.sqrt(
        torch.mean(difference.square())
    ).item()


def safe_nll(logits, targets):

    if not bool(torch.isfinite(logits).all().item()):
        return float("nan")

    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="mean"
    ).item()

# ==========================================
# 6. CONTROL THE MLP PRECISION
# ==========================================

state = {
    "mode": "FP32",
    "stress": "normal",
    "risk": None,
    "mlp_output": None
}

rows = []

for block_number in blocks_to_test:

    mlp = model.transformer.h[block_number - 1].mlp

    original_forward = mlp.forward

    def controlled_forward(hidden_states, *args, **kwargs):

        # Apply stress consistently in FP32
        modified = perturb(
            hidden_states.float(),
            state["stress"]
        )

        # Measure risk during standard AMP
        if state["mode"] == "AMP":
            state["risk"] = indicators(modified)

        # Protect selected MLP with FP32
        if state["mode"] == "SELECTIVE":

            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                output = original_forward(
                    modified, *args, **kwargs
                )

        else:
            output = original_forward(
                modified, *args, **kwargs
            )

        state["mlp_output"] = (
            output.detach().float().clone()
        )

        return output

    mlp.forward = controlled_forward

    # ======================================
    # 7. RUN ONE PRECISION MODE
    # ======================================

    def run(x, mode, stress):

        state["mode"] = mode
        state["stress"] = stress
        state["risk"] = None
        state["mlp_output"] = None

        with torch.inference_mode():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(mode != "FP32")
            ):
                logits = model(
                    x, use_cache=False
                ).logits

        return (
            logits[:, :-1, :].float(),
            state["mlp_output"],
            state["risk"]
        )

    # ======================================
    # 8. TEST ALL STRESS CONDITIONS
    # ======================================

    try:

        for stress in stresses:

            for batch_number in range(num_batches):

                start = batch_number * batch_size

                x = sequences[
                    start:start + batch_size
                ].to(device)

                targets = x[:, 1:]

                # FP32 reference
                reference, ref_mlp, _ = run(
                    x, "FP32", stress
                )

                # Standard AMP
                amp, amp_mlp, risks = run(
                    x, "AMP", stress
                )

                # Selective FP32
                selective, sel_mlp, _ = run(
                    x, "SELECTIVE", stress
                )

                amp_error = safe_rmse(
                    amp, reference
                )

                selective_error = safe_rmse(
                    selective, reference
                )

                amp_mlp_error = safe_rmse(
                    amp_mlp, ref_mlp
                )

                selective_mlp_error = safe_rmse(
                    sel_mlp, ref_mlp
                )

                amp_nll = safe_nll(
                    amp, targets
                )

                selective_nll = safe_nll(
                    selective, targets
                )

                fp32_nll = safe_nll(
                    reference, targets
                )

                rows.append({
                    "block": block_number,
                    "stress": stress,
                    "batch": batch_number,

                    **risks,

                    "fp32_finite": bool(
                        torch.isfinite(reference).all().item()
                    ),

                    "amp_finite": bool(
                        torch.isfinite(amp).all().item()
                    ),

                    "selective_finite": bool(
                        torch.isfinite(selective).all().item()
                    ),

                    "amp_logit_rmse": amp_error,
                    "selective_logit_rmse": selective_error,

                    "logit_rmse_gain": (
                        amp_error - selective_error
                    ),

                    "amp_mlp_rmse": amp_mlp_error,
                    "selective_mlp_rmse": selective_mlp_error,

                    "mlp_rmse_gain": (
                        amp_mlp_error - selective_mlp_error
                    ),

                    "fp32_nll": fp32_nll,
                    "amp_nll": amp_nll,
                    "selective_nll": selective_nll,

                    "nll_gain": (
                        amp_nll - selective_nll
                    )
                })

            print(
                "Block", block_number,
                "| Stress:", stress,
                "| Batches:", num_batches
            )

    finally:
        mlp.forward = original_forward

# ==========================================
# 9. SAVE RESULTS
# ==========================================

with open(
    "stress_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

# ==========================================
# 10. PRINT SUMMARY
# ==========================================

print("\n=== SUMMARY ===")

for block_number in blocks_to_test:

    for stress in stresses:

        group = [
            r for r in rows
            if r["block"] == block_number
            and r["stress"] == stress
        ]

        finite = [
            r for r in group
            if r["fp32_finite"]
            and r["amp_finite"]
            and r["selective_finite"]
        ]

        if finite:

            mean_gain = sum(
                r["logit_rmse_gain"] for r in finite
            ) / len(finite)

            mean_nll = sum(
                r["nll_gain"] for r in finite
            ) / len(finite)

            print(
                "Block:", block_number,
                "| Stress:", stress,
                "| Finite:", len(finite),
                "| RMSE gain:", round(mean_gain, 6),
                "| NLL gain:", round(mean_nll, 6)
            )

        else:

            print(
                "Block:", block_number,
                "| Stress:", stress,
                "| Numerical failure: inspect CSV"
            )

print("\nEXPERIMENT 10 COMPLETED")
print("Results saved to stress_results.csv")
