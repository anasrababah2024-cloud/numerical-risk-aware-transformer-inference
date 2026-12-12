from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# Project directory
project_dir = Path.home() / "research" / "project14"
model_dir = project_dir / "models" / "distilgpt2"
dataset_file = project_dir / "wiki.test.tokens"

# 1. Download WikiText-2 test dataset
print("Downloading WikiText-2...")

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="test"
)

text = "\n".join(dataset["text"])
dataset_file.write_text(text, encoding="utf-8")

print("Dataset saved:", dataset_file)
print("Characters:", len(text))

# 2. Download pretrained model
print("Downloading DistilGPT-2...")

model_id = "distilbert/distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

# 3. Save locally
model_dir.mkdir(parents=True, exist_ok=True)

tokenizer.save_pretrained(model_dir)
model.save_pretrained(model_dir)

print("Model saved:", model_dir)
print("Preparation completed!")
