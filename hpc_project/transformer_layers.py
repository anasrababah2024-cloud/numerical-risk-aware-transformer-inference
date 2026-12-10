import csv
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# =============================================
# 1. SETTINGS
# =============================================

device = "cuda"
model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

sequence_length = 128
batch_size = 2

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== PROJECT 14: LAYER ANALYSIS ===")
print("GPU:", torch.cuda.get_device_name(0))

# =============================================
# 2. LOAD MODEL
# =============================================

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

blocks = model.transformer.h

print("Number of transformer blocks:", len(blocks))
print("Hidden size:", model.config.n_embd)
print("Attention heads:", model.config.n_head)

# =============================================
# 3. PREPARE THE SAME TEXT INPUTS
# =============================================

text = Path(data_path).read_text(encoding="utf-8")

# Suppress the tokenizer warning for long tokenized text.
# We will feed only short sequences into the model.
encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
    verbose=False
)["input_ids"][0]

needed = batch_size * sequence_length

if encoded.numel() < needed:
    raise RuntimeError("Not enough tokens")

input_ids = encoded[:needed].reshape(
    batch_size, sequence_length
).to(device)

print("Model input shape:", tuple(input_ids.shape))

# =============================================
# 4. REGISTER FORWARD HOOKS
# =============================================

activations = {}
handles = []

def make_hook(name):

    def hook(module, inputs, output):

        # Some modules return a tuple.
        # Their first element is the main activation.
        tensor = output[0] if isinstance(output, tuple) else output

        if torch.is_tensor(tensor):
            activations[name] = {
                "values": tensor.detach().float().clone(),
                "dtype": str(tensor.dtype)
            }

    return hook


for i, block in enumerate(blocks):

    modules = {
        "ln_1": block.ln_1,
        "attention": block.attn,
        "ln_2": block.ln_2,
        "mlp": block.mlp,
        "block_output": block
    }

    for name, module in modules.items():

        label = f"block_{i+1}_{name}"

        handle = module.register_forward_hook(
            make_hook(label)
        )

        handles.append(handle)

# Capture final LayerNorm too
handles.append(
    model.transformer.ln_f.register_forward_hook(
        make_hook("final_layernorm")
    )
)

# =============================================
# 5. RUN MODEL IN TWO PRECISION MODES
# =============================================

def run_and_capture(use_amp):

    activations.clear()

    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):
            logits = model(
                input_ids,
                use_cache=False
            ).logits

    torch.cuda.synchronize()

    # Copy the captured activation dictionary.
    saved = {
        name: {
            "values": item["values"],
            "dtype": item["dtype"]
        }
        for name, item in activations.items()
    }

    return saved, logits.detach().float().clone()


print("\nRunning FP32...")
fp32_activations, fp32_logits = run_and_capture(False)

print("Running FP16 AMP...")
amp_activations, amp_logits = run_and_capture(True)

# Remove the hooks: no longer needed
for handle in handles:
    handle.remove()

# =============================================
# 6. COMPARE LAYER ACTIVATIONS
# =============================================

results = []

print("\n=== LAYER COMPARISON ===")

for name in fp32_activations:

    ref = fp32_activations[name]["values"]
    test = amp_activations[name]["values"]

    difference = test - ref

    max_error = difference.abs().max().item()

    rmse = torch.sqrt(
        torch.mean(difference.square())
    ).item()

    relative_l2 = (
        torch.linalg.vector_norm(difference)
        / (torch.linalg.vector_norm(ref) + 1e-12)
    ).item()

    finite = bool(torch.isfinite(test).all().item())

    amp_dtype = amp_activations[name]["dtype"]

    print(
        name,
        "| AMP dtype:", amp_dtype,
        "| Max error:", round(max_error, 6),
        "| RMSE:", round(rmse, 6),
        "| Relative L2:", round(relative_l2, 6),
        "| Finite:", finite
    )

    results.append([
        name,
        amp_dtype,
        max_error,
        rmse,
        relative_l2,
        finite
    ])

# =============================================
# 7. COMPARE FINAL MODEL PREDICTIONS
# =============================================

logit_difference = amp_logits - fp32_logits

logit_rmse = torch.sqrt(
    torch.mean(logit_difference.square())
).item()

fp32_prediction = fp32_logits.argmax(dim=-1)
amp_prediction = amp_logits.argmax(dim=-1)

agreement = (
    (fp32_prediction == amp_prediction)
    .float()
    .mean()
    .item()
)

print("\n=== FINAL LOGITS ===")
print("Logit RMSE:", logit_rmse)
print("Top-1 prediction agreement:", agreement)

# =============================================
# 8. SAVE RESULTS
# =============================================

with open(
    "transformer_layers.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "layer",
        "amp_dtype",
        "max_absolute_error",
        "rmse",
        "relative_l2_error",
        "all_finite"
    ])

    writer.writerows(results)

print("\nLAYER ANALYSIS COMPLETED")
print("Results saved to transformer_layers.csv")
