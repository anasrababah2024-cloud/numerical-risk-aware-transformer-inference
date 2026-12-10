import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ======================================
# 1. EXPERIMENT SETTINGS
# ======================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

sequence_length = 128
num_sequences = 32
batch_size = 2

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 7: SELECTIVE FP32 ===")
print("GPU:", torch.cuda.get_device_name(0))

# ======================================
# 2. LOAD MODEL AND DATA
# ======================================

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

required = num_sequences * sequence_length

if encoded.numel() < required:
    raise RuntimeError("Not enough tokens")

tokens = encoded[:required].reshape(
    num_sequences, sequence_length
)

blocks = model.transformer.h

print("Number of blocks:", len(blocks))
print("Tokens used:", required)

# ======================================
# 3. SELECTIVELY FORCE ONE MODULE TO FP32
# ======================================

def install_fp32_override(module):

    original_forward = module.forward

    def forced_fp32_forward(*args, **kwargs):

        # Copy positional arguments so we can edit them.
        args = list(args)

        # First argument is hidden_states.
        # Make sure it is FP32.
        args[0] = args[0].float()

        # Disable autocast inside this module only.
        with torch.autocast(
            device_type="cuda",
            enabled=False
        ):
            return original_forward(*args, **kwargs)

    module.forward = forced_fp32_forward

    return original_forward


# ======================================
# 4. EVALUATION FUNCTION
# ======================================

def evaluate(use_amp, reference_predictions=None):

    total_loss = 0.0
    total_tokens = 0

    same_predictions = 0
    compared_predictions = 0
    recorded_predictions = []

    with torch.inference_mode():

        for i in range(0, num_sequences, batch_size):

            x = tokens[i:i + batch_size].to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                logits = model(
                    x, use_cache=False
                ).logits

            # Use FP32 for evaluation calculations.
            prediction_logits = logits[:, :-1, :].float()
            targets = x[:, 1:]

            loss = F.cross_entropy(
                prediction_logits.reshape(
                    -1, prediction_logits.size(-1)
                ),
                targets.reshape(-1),
                reduction="sum"
            )

            total_loss += loss.item()
            total_tokens += targets.numel()

            predicted_ids = prediction_logits.argmax(
                dim=-1
            ).cpu()

            if reference_predictions is None:
                recorded_predictions.append(predicted_ids)
            else:
                ref = reference_predictions[
                    i // batch_size
                ]

                same_predictions += (
                    predicted_ids == ref
                ).sum().item()

                compared_predictions += ref.numel()

    perplexity = math.exp(total_loss / total_tokens)

    agreement = None

    if reference_predictions is not None:
        agreement = same_predictions / compared_predictions

    return perplexity, agreement, recorded_predictions


# ======================================
# 5. FP32 REFERENCE
# ======================================

print("\nRunning FP32 reference...")

reference_ppl, _, reference_predictions = evaluate(
    use_amp=False
)

print("FP32 perplexity:", reference_ppl)

# ======================================
# 6. STANDARD AMP BASELINE
# ======================================

print("\nRunning standard AMP...")

amp_ppl, amp_agreement, _ = evaluate(
    use_amp=True,
    reference_predictions=reference_predictions
)

print("AMP perplexity:", amp_ppl)
print("AMP top-1 agreement:", amp_agreement)

results = []

results.append([
    "FP32",
    "none",
    reference_ppl,
    0.0,
    1.0
])

results.append([
    "AMP",
    "none",
    amp_ppl,
    amp_ppl - reference_ppl,
    amp_agreement
])

# ======================================
# 7. TEST ONE FP32 MODULE AT A TIME
# ======================================

for block_index, block in enumerate(blocks):

    for module_name in ["attention", "mlp"]:

        if module_name == "attention":
            module = block.attn
        else:
            module = block.mlp

        label = f"block_{block_index+1}_{module_name}"

        print("\nTesting:", label)

        # Temporarily replace module.forward.
        original_forward = install_fp32_override(module)

        try:
            ppl, agreement, _ = evaluate(
                use_amp=True,
                reference_predictions=reference_predictions
            )
        finally:
            # Restore the original model behavior.
            module.forward = original_forward

        ppl_difference = ppl - reference_ppl

        print("Perplexity:", round(ppl, 6))
        print("Difference from FP32:", round(ppl_difference, 6))
        print("Top-1 agreement:", round(agreement, 6))

        results.append([
            "AMP_selective_FP32",
            label,
            ppl,
            ppl_difference,
            agreement
        ])

# ======================================
# 8. SAVE RESULTS
# ======================================

with open(
    "selective_precision.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "mode",
        "protected_module",
        "perplexity",
        "ppl_minus_fp32",
        "top1_agreement_with_fp32"
    ])

    writer.writerows(results)

print("\nEXPERIMENT 7 COMPLETED")
print("Saved selective_precision.csv")
