"""Download public pretrained model; preserve original archived dataset files."""
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
root = Path(__file__).resolve().parent
dest = root / "models" / "distilgpt2"
dest.mkdir(parents=True, exist_ok=True)
model_id = "distilbert/distilgpt2"
AutoTokenizer.from_pretrained(model_id).save_pretrained(dest)
AutoModelForCausalLM.from_pretrained(model_id).save_pretrained(dest)
print("Model saved:", dest)
