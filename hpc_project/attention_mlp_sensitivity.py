import csv
import math
import platform
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

# ============================================================
# EXPERIMENT 18: ATTENTION VS MLP NUMERICAL SENSITIVITY
# ============================================================

DEVICE = "cuda"
MODEL_PATH = "./models/distilgpt2"

VALID_FILE = "wiki.valid.tokens"
TEST_FILE = "wiki.test.tokens"

BATCH_SIZE = 2
SEQ_LEN = 128

CAL_BATCHES = 3
EVAL_BATCHES = 4

CAL_START_TOKEN = 12000
EVAL_START_TOKEN = 64000

STRESSES = [
    ("normal", 0.0),
    ("offset", 30.0),
    ("offset", 60.0),
    ("offset", 90.0),
    ("offset", 120.0),
    ("offset", 150.0),
    ("scale", 16.0),
]

# This policy is frozen from our previous project.
TOP4 = {
    "B2.mlp.c_proj",
    "B3.mlp.c_proj",
    "B5.mlp.c_proj",
    "B6.mlp.c_proj",
}

assert torch.cuda.is_available(), "A CUDA GPU is required"

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("=== EXPERIMENT 18: ATTENTION VS MLP ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("Transformers:", transformers.__version__, flush=True)

# ============================================================
# 1. LOAD PRETRAINED MODEL
# ============================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    attn_implementation="eager"
).float().to(DEVICE).eval()

model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print(
    "Attention backend:",
    model.config._attn_implementation,
    flush=True
)

assert model.config._attn_implementation == "eager"
assert len(model.transformer.h) == 6

# ============================================================
# 2. LOAD WIKITEXT TOKENS
# ============================================================

def load_tokens(filename):

    if not Path(filename).is_file():
        raise FileNotFoundError(filename)

    text = Path(filename).read_text(encoding="utf-8")

    return tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        verbose=False
    )["input_ids"][0]


valid_tokens = load_tokens(VALID_FILE)
test_tokens = load_tokens(TEST_FILE)


def get_batches(ids, start, count):

    n = count * BATCH_SIZE * SEQ_LEN

    if ids.numel() < start + n:
        raise RuntimeError("Not enough tokens for requested batches")

    x = ids[start:start + n].reshape(
        count * BATCH_SIZE,
        SEQ_LEN
    )

    return [
        x[i:i + BATCH_SIZE].to(DEVICE)
        for i in range(0, x.shape[0], BATCH_SIZE)
    ]


SPLITS = {
    "calibration": get_batches(
        valid_tokens,
        CAL_START_TOKEN,
        CAL_BATCHES
    ),
    "evaluation": get_batches(
        test_tokens,
        EVAL_START_TOKEN,
        EVAL_BATCHES
    ),
}

# ============================================================
# 3. REGISTER ALL PROJECTION AND SUBLAYER MODULES
# ============================================================

modules = {}

for index, block in enumerate(model.transformer.h, start=1):

    modules[f"B{index}.attn"] = block.attn
    modules[f"B{index}.attn.c_attn"] = block.attn.c_attn
    modules[f"B{index}.attn.c_proj"] = block.attn.c_proj

    modules[f"B{index}.mlp"] = block.mlp
    modules[f"B{index}.mlp.c_fc"] = block.mlp.c_fc
    modules[f"B{index}.mlp.c_proj"] = block.mlp.c_proj


original_forward = {
    name: module.forward
    for name, module in modules.items()
}

# Shared state for one forward pass.
state = {
    "block": None,
    "location": None,
    "kind": "normal",
    "value": 0.0,
    "protected": set(),
    "trace": False,
}

stage_trace = {}


def tensor_stats(x):

    is_good = torch.isfinite(x)

    safe_values = torch.where(
        is_good,
        x.float().abs(),
        torch.zeros_like(x, dtype=torch.float32)
    )

    return {
        "dtype": str(x.dtype),
        "nonfinite": int((~is_good).sum().item()),
        "max_finite_abs": float(safe_values.max().item())
    }


# ============================================================
# 4. WRAP SELECTED PROJECTIONS OR COMPLETE SUBLAYERS
# ============================================================

def make_precision_wrapper(name, original):

    def wrapped(*args, **kwargs):

        if name in state["protected"]:

            # Both FP32 inputs and FP32 stored weights.
            with torch.autocast(
                device_type="cuda",
                enabled=False
            ):
                new_args = (
                    args[0].float(),
                ) + tuple(args[1:])

                return original(*new_args, **kwargs)

        return original(*args, **kwargs)

    return wrapped


for name, module in modules.items():

    module.forward = make_precision_wrapper(
        name,
        original_forward[name]
    )

# ============================================================
# 5. MATCHED STRESS INJECTION
# ============================================================

def make_stress_hook(block_number, location):

    def hook(module, args):

        if (
            state["block"] != block_number
            or state["location"] != location
        ):
            return None

        kind = state["kind"]
        value = state["value"]

        x = args[0]

        if kind == "normal":

            modified = x

        elif kind == "offset":

            modified = x.float() + value

        elif kind == "scale":

            modified = x.float() * value

        else:
            raise ValueError("Unknown stress condition")

        if state["trace"]:
            stage_trace["input"] = tensor_stats(modified)

        return (modified,) + tuple(args[1:])

    return hook


handles = []

for block_number, block in enumerate(
    model.transformer.h,
    start=1
):

    handles.append(
        block.attn.register_forward_pre_hook(
            make_stress_hook(block_number, "attention")
        )
    )

    handles.append(
        block.mlp.register_forward_pre_hook(
            make_stress_hook(block_number, "mlp")
        )
    )

# ============================================================
# 6. RECORD INTERMEDIATE AMP STAGES
# ============================================================

def make_output_hook(block_number, location, label):

    def hook(module, args, output):

        if (
            state["trace"]
            and state["block"] == block_number
            and state["location"] == location
        ):

            if torch.is_tensor(output):
                stage_trace[label] = tensor_stats(output)

    return hook


def make_input_hook(block_number, location, label):

    def hook(module, args):

        if (
            state["trace"]
            and state["block"] == block_number
            and state["location"] == location
        ):
            stage_trace[label] = tensor_stats(args[0])

    return hook


for block_number, block in enumerate(
    model.transformer.h,
    start=1
):

    # Attention: fused QKV, context, output projection.
    handles.append(
        block.attn.c_attn.register_forward_hook(
            make_output_hook(
                block_number, "attention", "qkv"
            )
        )
    )

    handles.append(
        block.attn.c_proj.register_forward_pre_hook(
            make_input_hook(
                block_number, "attention", "context"
            )
        )
    )

    handles.append(
        block.attn.c_proj.register_forward_hook(
            make_output_hook(
                block_number, "attention", "attn_proj"
            )
        )
    )

    # MLP: first projection, GELU output, final projection.
    handles.append(
        block.mlp.c_fc.register_forward_hook(
            make_output_hook(
                block_number, "mlp", "mlp_fc"
            )
        )
    )

    handles.append(
        block.mlp.c_proj.register_forward_pre_hook(
            make_input_hook(
                block_number, "mlp", "gelu"
            )
        )
    )

    handles.append(
        block.mlp.c_proj.register_forward_hook(
            make_output_hook(
                block_number, "mlp", "mlp_proj"
            )
        )
    )

# ============================================================
# 7. DEFINE PROTECTION POLICIES
# ============================================================

def protection_set(policy, block):

    if policy in ("AMP", "FP32"):
        return set()

    if policy == "TOP4":
        return set(TOP4)

    if policy == "ATT_QKV":
        return {f"B{block}.attn.c_attn"}

    if policy == "ATT_PROJ":
        return {f"B{block}.attn.c_proj"}

    if policy == "ATT_FULL":
        return {f"B{block}.attn"}

    if policy == "MLP_FC":
        return {f"B{block}.mlp.c_fc"}

    if policy == "MLP_PROJ":
        return {f"B{block}.mlp.c_proj"}

    if policy == "MLP_FULL":
        return {f"B{block}.mlp"}

    raise ValueError(policy)


ATTENTION_POLICIES = [
    "FP32", "AMP",
    "ATT_QKV", "ATT_PROJ", "ATT_FULL",
    "TOP4"
]

MLP_POLICIES = [
    "FP32", "AMP",
    "MLP_FC", "MLP_PROJ", "MLP_FULL",
    "TOP4"
]

# ============================================================
# 8. RUN A MODEL FORWARD PASS
# ============================================================

@torch.inference_mode()
def run_model(
    x,
    policy,
    block,
    location,
    kind,
    value,
    trace=False
):

    stage_trace.clear()

    state.update({
        "block": block,
        "location": location,
        "kind": kind,
        "value": value,
        "protected": protection_set(policy, block),
        "trace": trace
    })

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(policy != "FP32")
    ):

        output = model(
            x,
            use_cache=False,
            output_attentions=(trace and location == "attention"),
            return_dict=True
        )

    if trace and location == "attention":

        weights = output.attentions

        if (
            weights is not None
            and len(weights) >= block
            and weights[block - 1] is not None
        ):
            stage_trace["softmax"] = tensor_stats(
                weights[block - 1]
            )

    logits = output.logits[:, :-1, :].float()

    return logits, dict(stage_trace)


def all_finite(x):
    return bool(torch.isfinite(x).all().item())


def count_nonfinite(x):
    return int((~torch.isfinite(x)).sum().item())


def compute_rmse(x, ref):

    if not all_finite(x) or not all_finite(ref):
        return float("nan")

    return float(
        torch.sqrt(
            ((x - ref).float() ** 2).mean()
        ).item()
    )


# ============================================================
# 9. IDENTIFY FIRST OBSERVED NON-FINITE STAGE
# ============================================================

def first_bad_stage(location, trace):

    if location == "attention":

        order = [
            "input",
            "qkv",
            "softmax",
            "context",
            "attn_proj"
        ]

    else:

        order = [
            "input",
            "mlp_fc",
            "gelu",
            "mlp_proj"
        ]

    for stage in order:

        stats = trace.get(stage)

        if stats is not None and stats["nonfinite"] > 0:
            return stage

    return "none_observed"


# ============================================================
# 10. CSV EXPORT HELPER
# ============================================================

def write_csv(filename, rows):

    if not rows:
        raise RuntimeError("Empty results for " + filename)

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", filename, flush=True)


# ============================================================
# 11. ATTENTION-VERSUS-MLP COMPARISON
# ============================================================

results = []
diagnostics = []

for split, batches in SPLITS.items():

    print("\nSPLIT:", split, flush=True)

    for location in ["attention", "mlp"]:

        policies = (
            ATTENTION_POLICIES
            if location == "attention"
            else MLP_POLICIES
        )

        for block in range(1, 7):

            print(
                "Processing", split, location,
                "Block", block,
                flush=True
            )

            for kind, value in STRESSES:

                for batch_index, x in enumerate(batches):

                    outputs = {}
                    amp_trace = {}

                    for policy in policies:

                        trace_enabled = (policy == "AMP")

                        y, trace_data = run_model(
                            x=x,
                            policy=policy,
                            block=block,
                            location=location,
                            kind=kind,
                            value=value,
                            trace=trace_enabled
                        )

                        outputs[policy] = y

                        if trace_enabled:
                            amp_trace = trace_data

                    reference = outputs["FP32"]
                    amp_output = outputs["AMP"]

                    fp32_ok = all_finite(reference)
                    amp_ok = all_finite(amp_output)

                    # Detailed stages, from the actual AMP pass.
                    for stage, stats in amp_trace.items():

                        diagnostics.append({
                            "split": split,
                            "location": location,
                            "block": block,
                            "kind": kind,
                            "value": value,
                            "batch": batch_index,
                            "stage": stage,
                            "dtype": stats["dtype"],
                            "nonfinite": stats["nonfinite"],
                            "max_finite_abs": stats["max_finite_abs"],
                            "first_bad_stage": first_bad_stage(
                                location, amp_trace
                            )
                        })

                    # Model-level effect of each protected policy.
                    for policy, y in outputs.items():

                        ok = all_finite(y)

                        rescued = (
                            fp32_ok
                            and not amp_ok
                            and ok
                        )

                        introduced = (
                            fp32_ok
                            and amp_ok
                            and not ok
                        )

                        results.append({
                            "split": split,
                            "location": location,
                            "block": block,
                            "kind": kind,
                            "value": value,
                            "batch": batch_index,
                            "policy": policy,
                            "fp32_finite": fp32_ok,
                            "amp_finite": amp_ok,
                            "policy_finite": ok,
                            "nonfinite_logits": count_nonfinite(y),
                            "rescued": int(rescued),
                            "introduced": int(introduced),
                            "logit_rmse_vs_fp32": compute_rmse(
                                y, reference
                            ),
                        })

                    del outputs

# ============================================================
# 12. AGGREGATE RESULTS
# ============================================================

summary = []

for split in SPLITS:

    for location in ["attention", "mlp"]:

        policies = (
            ATTENTION_POLICIES
            if location == "attention"
            else MLP_POLICIES
        )

        for policy in policies:

            group = [
                r for r in results
                if r["split"] == split
                and r["location"] == location
                and r["policy"] == policy
                and r["fp32_finite"]
            ]

            failures = sum(
                not r["policy_finite"]
                for r in group
            )

            amp_failures = sum(
                not r["amp_finite"]
                for r in group
            )

            rescues = sum(r["rescued"] for r in group)
            introduced = sum(r["introduced"] for r in group)

            finite_errors = [
                r["logit_rmse_vs_fp32"]
                for r in group
                if math.isfinite(r["logit_rmse_vs_fp32"])
            ]

            record = {
                "split": split,
                "location": location,
                "policy": policy,
                "eligible_cases": len(group),
                "amp_failures": amp_failures,
                "policy_failures": failures,
                "rescued": rescues,
                "introduced": introduced,
                "failure_rate": (
                    failures / len(group)
                    if group else float("nan")
                ),
                "mean_finite_logit_rmse": (
                    sum(finite_errors) / len(finite_errors)
                    if finite_errors else float("nan")
                ),
            }

            summary.append(record)

            print("SUMMARY:", record, flush=True)


write_csv(
    "exp18_attention_mlp_cases.csv",
    results
)

write_csv(
    "exp18_attention_mlp_stages.csv",
    diagnostics
)

write_csv(
    "exp18_attention_mlp_summary.csv",
    summary
)

# ============================================================
# 13. RESTORE ORIGINAL MODEL METHODS
# ============================================================

for handle in handles:
    handle.remove()

for name, module in modules.items():
    module.forward = original_forward[name]

print("\nEXPERIMENT 18 COMPLETED", flush=True)
