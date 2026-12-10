import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import math
import csv
import time
from pathlib import Path

# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

device = "cuda"

model_path = "./models/distilgpt2"
data_path = "wiki.test.tokens"

sequence_length = 128
num_sequences = 32
batch_size = 2

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== PROJECT 14: REAL TRANSFORMER ===")
print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 2. LOAD PRETRAINED TRANSFORMER
# ==========================================

print("\nLoading DistilGPT-2...")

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

print("Model loaded successfully!")

# ==========================================
# 3. LOAD AND TOKENIZE WIKITEXT
# ==========================================

print("\nLoading WikiText dataset...")

text = Path(data_path).read_text(encoding="utf-8")

encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False
)["input_ids"][0]

required_tokens = sequence_length * num_sequences

if encoded.numel() < required_tokens:
    raise RuntimeError("Not enough dataset tokens")

tokens = encoded[:required_tokens].reshape(
    num_sequences,
    sequence_length
)

print("Token sequences:", tokens.shape)

# ==========================================
# 4. RUN FP32 AND FP16 AMP
# ==========================================

results = []

for mode in ["FP32", "FP16_AMP"]:

    print("\n=================================")
    print("Testing mode:", mode)

    use_amp = mode == "FP16_AMP"

    total_loss = 0.0
    total_tokens = 0

    torch.cuda.reset_peak_memory_stats()

    # GPU warm-up
    warmup = tokens[:batch_size].to(device)

    with torch.inference_mode():

        for _ in range(3):

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                _ = model(warmup).logits

    torch.cuda.synchronize()

    start = time.perf_counter()

    # Evaluate each batch
    with torch.inference_mode():

        for i in range(0, num_sequences, batch_size):

            x = tokens[i:i + batch_size].to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                logits = model(x).logits

            # Predict next token
            predictions = logits[:, :-1, :].float()
            targets = x[:, 1:]

            # Cross-entropy loss
            loss = F.cross_entropy(
                predictions.reshape(
                    -1,
                    predictions.size(-1)
                ),
                targets.reshape(-1),
                reduction="sum"
            )

            total_loss += loss.item()
            total_tokens += targets.numel()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # ======================================
    # 5. COMPUTE METRICS
    # ======================================

    average_loss = total_loss / total_tokens
    perplexity = math.exp(average_loss)

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    print("Perplexity:", round(perplexity, 4))
    print("Elapsed time (s):", round(elapsed, 4))
    print("Peak GPU memory (MiB):", round(peak_memory, 2))

    results.append([
        mode,
        perplexity,
        elapsed,
        peak_memory
    ])

# ==========================================
# 6. SAVE RESULTS
# ==========================================

with open(
    "transformer_baseline.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "mode",
        "perplexity",
        "elapsed_seconds",
        "peak_allocated_MiB"
    ])

    writer.writerows(results)

print("\nTRANSFORMER BASELINE COMPLETED")
print("Results saved to transformer_baseline.csv")
