import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# 1. EXPERIMENT 17: FIX THE POLICY BEFORE FINAL TESTING
# ============================================================

DEVICE = "cuda"
MODEL_PATH = "./models/distilgpt2"
VALID_PATH = "wiki.valid.tokens"
TEST_PATH = "wiki.test.tokens"

SEQ_LEN = 128
CAL_BATCHES = 6
TEST_STRESS_BATCHES = 8
QUALITY_TEST_SEQUENCES = 256
QUALITY_BATCH_SIZE = 2

TEST_STRESS_START = 384
TIMING_START_TOKEN = 512 * 128

CAL_OFFSETS = [135.0, 150.0, 160.0]

TEST_STRESSES = [
    ("offset", 90.0),
    ("offset", 105.0),
    ("offset", 120.0),
    ("offset", 140.0),
    ("offset", 155.0),
    ("offset", 175.0),
    ("offset", 200.0),
    ("scale", 16.0),
    ("near_constant", 0.001),
]

TIMING_SHAPES = [
    (2, 128),
    (8, 256),
    (16, 512),
]

TIMING_WARMUPS = 5
TIMING_REPEATS = 30

assert torch.cuda.is_available(), "CUDA GPU required"

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print(
    "=== EXPERIMENT 17: FINAL PRECISION VALIDATION ===",
    flush=True
)
print("GPU:", torch.cuda.get_device_name(0), flush=True)

# ============================================================
# 2. LOAD MODEL AND OFFICIAL DATASET SPLITS
# ============================================================

for filename in [VALID_PATH, TEST_PATH]:
    if not Path(filename).is_file():
        raise FileNotFoundError(
            filename + " is missing. Prepare the official "
            "WikiText split on the login node first."
        )

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True
).float().to(DEVICE).eval()

model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

def read_tokens(path):

    text = Path(path).read_text(encoding="utf-8")

    return tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        verbose=False
    )["input_ids"][0]


valid_ids = read_tokens(VALID_PATH)
test_ids = read_tokens(TEST_PATH)

need_cal = CAL_BATCHES * 2 * SEQ_LEN

need_test = max(
    QUALITY_TEST_SEQUENCES * SEQ_LEN,
    (TEST_STRESS_START + TEST_STRESS_BATCHES * 2)
    * SEQ_LEN,
    TIMING_START_TOKEN + 16 * 512
)

if (
    valid_ids.numel() < need_cal
    or test_ids.numel() < need_test
):
    raise RuntimeError(
        "Not enough tokens in validation/test split"
    )

def select_batches(
    ids,
    start_sequence,
    num_batches,
    batch_size=2
):

    start = start_sequence * SEQ_LEN
    count = num_batches * batch_size * SEQ_LEN

    block = ids[
        start:start + count
    ].reshape(
        num_batches * batch_size,
        SEQ_LEN
    )

    return [
        block[i:i + batch_size].to(DEVICE)
        for i in range(
            0,
            block.shape[0],
            batch_size
        )
    ]


cal_batches = select_batches(
    valid_ids,
    0,
    CAL_BATCHES
)

test_stress_batches = select_batches(
    test_ids,
    TEST_STRESS_START,
    TEST_STRESS_BATCHES
)

quality_batches = select_batches(
    test_ids,
    0,
    QUALITY_TEST_SEQUENCES // QUALITY_BATCH_SIZE,
    QUALITY_BATCH_SIZE
)

print("Validation token count:", valid_ids.numel())
print("Test token count:", test_ids.numel())
print("Calibration batches:", len(cal_batches))
print("Test stress batches:", len(test_stress_batches))
print("Test quality batches:", len(quality_batches))

# ============================================================
# 3. INSTALL FP32 PROTECTION WRAPPERS
# ============================================================

TOP2 = (
    "B2.c_proj",
    "B3.c_proj"
)

TOP3 = TOP2 + (
    "B6.c_proj",
)

POLICIES = {
    "FP32": (),
    "AMP": (),
    "Top2": TOP2,
    "Top3": TOP3,
    "Top4_FC": TOP3 + ("B5.c_fc",),
    "Top4_PROJ": TOP3 + ("B5.c_proj",),
}

state = {
    "policy": "AMP",
    "stress_block": None,
    "stress_kind": "none",
    "stress_value": 0.0
}

modules = {}

for idx, block in enumerate(
    model.transformer.h,
    start=1
):

    modules[f"B{idx}.c_fc"] = block.mlp.c_fc
    modules[f"B{idx}.c_proj"] = block.mlp.c_proj

originals = {
    name: module.forward
    for name, module in modules.items()
}

def make_wrapper(name, original):

    def wrapped(*args, **kwargs):

        if name in POLICIES[state["policy"]]:

            with torch.autocast(
                "cuda",
                enabled=False
            ):

                return original(
                    args[0].float(),
                    *args[1:],
                    **kwargs
                )

        return original(*args, **kwargs)

    return wrapped


for name, module in modules.items():

    module.forward = make_wrapper(
        name,
        originals[name]
    )

# ============================================================
# 4. OPTIONAL NUMERICAL STRESS HOOKS
# ============================================================

def stress_hook_for(block_number):

    def hook(module, args):

        if state["stress_block"] != block_number:
            return None

        x = args[0].float()

        kind = state["stress_kind"]
        value = state["stress_value"]

        if kind == "offset":
            modified = x + value

        elif kind == "scale":
            modified = x * value

        elif kind == "near_constant":

            mu = x.mean(
                dim=-1,
                keepdim=True
            )

            modified = mu + value * (x - mu)

        else:
            raise ValueError(kind)

        return (modified,) + tuple(args[1:])

    return hook


hooks = [
    block.mlp.register_forward_pre_hook(
        stress_hook_for(idx)
    )
    for idx, block in enumerate(
        model.transformer.h,
        start=1
    )
]

# ============================================================
# 5. SHARED INFERENCE FUNCTION
# ============================================================

@torch.inference_mode()
def run(
    x,
    policy,
    block=None,
    kind="none",
    value=0.0,
    fp32_logits=True
):

    state.update(
        policy=policy,
        stress_block=block,
        stress_kind=kind,
        stress_value=value
    )

    with torch.autocast(
        "cuda",
        dtype=torch.float16,
        enabled=(policy != "FP32")
    ):

        logits = model(
            x,
            use_cache=False
        ).logits[:, :-1, :]

    return (
        logits.float()
        if fp32_logits
        else logits
    )


def finite(x):

    return bool(
        torch.isfinite(x).all().item()
    )


def save_csv(filename, rows):

    if not rows:
        raise RuntimeError(
            "No rows to save in " + filename
        )

    with open(
        filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", filename, flush=True)

# ============================================================
# 6. ISOLATE BLOCK 5'S FIRST FAILURE
#    USE VALIDATION DATA ONLY
# ============================================================

print(
    "\n=== BLOCK 5 DIAGNOSTICS: VALIDATION ONLY ===",
    flush=True
)

block5 = model.transformer.h[4].mlp

captured = []

def capture_mlp_input(module, args):

    captured.append(
        args[0].detach().float().clone()
    )


handle = block5.register_forward_pre_hook(
    capture_mlp_input
)

for x in cal_batches:
    _ = run(x, "Top3")

handle.remove()

stage_rows = []
first_failures = []

with torch.inference_mode():

    for batch_idx, original_x in enumerate(captured):

        x = original_x + 150.0

        # FP32 computation
        with torch.autocast(
            "cuda",
            enabled=False
        ):

            h32 = block5.c_fc(x)
            a32 = block5.act(h32)
            y32 = block5.c_proj(a32)

        # FP16 AMP computation
        with torch.autocast(
            "cuda",
            dtype=torch.float16
        ):

            h16 = block5.c_fc(x)
            a16 = block5.act(h16)
            y16 = block5.c_proj(a16)

        pairs = [
            ("input", x, x),
            ("c_fc", h32, h16),
            ("gelu", a32, a16),
            ("c_proj", y32, y16)
        ]

        first = "none"

        for stage, ref, amp in pairs:

            n_bad = int(
                (~torch.isfinite(amp)).sum().item()
            )

            if first == "none" and n_bad:
                first = stage

            stage_rows.append({
                "batch": batch_idx,
                "stage": stage,
                "amp_dtype": str(amp.dtype),
                "fp32_max_abs": ref.abs().max().item(),
                "fp32_above_65504": int(
                    (ref.abs() > 65504).sum().item()
                ),
                "amp_nonfinite": n_bad,
            })

        first_failures.append(first)

        print(
            "Validation batch",
            batch_idx,
            "first failure:",
            first
        )

save_csv(
    "exp17_block5_diagnosis.csv",
    stage_rows
)

# ============================================================
# 7. CALIBRATE THE FOURTH PROJECTION
#    NO TEST DATA USED FOR SELECTION
# ============================================================

print(
    "\n=== CANDIDATE CALIBRATION: VALIDATION ONLY ===",
    flush=True
)

cal_rows = []

scores = {
    name: {
        "rescues": 0,
        "introduced": 0
    }
    for name in [
        "Top4_FC",
        "Top4_PROJ"
    ]
}

for offset in CAL_OFFSETS:

    for batch_idx, x in enumerate(cal_batches):

        outcome = {}

        for name in [
            "FP32",
            "AMP",
            "Top3",
            "Top4_FC",
            "Top4_PROJ"
        ]:

            outcome[name] = finite(
                run(
                    x,
                    name,
                    5,
                    "offset",
                    offset
                )
            )

        cal_rows.append({
            "offset": offset,
            "batch": batch_idx,
            **{
                name + "_finite": flag
                for name, flag in outcome.items()
            }
        })

        if outcome["FP32"]:

            for name in scores:

                scores[name]["rescues"] += int(
                    not outcome["Top3"]
                    and outcome[name]
                )

                scores[name]["introduced"] += int(
                    outcome["Top3"]
                    and not outcome[name]
                )

save_csv(
    "exp17_calibration.csv",
    cal_rows
)

# Tie-break using the isolated diagnostic.
prefer = (
    "Top4_FC"
    if first_failures.count("c_fc")
    > first_failures.count("c_proj")
    else "Top4_PROJ"
)

chosen = max(
    scores,
    key=lambda name: (
        scores[name]["rescues"],
        -scores[name]["introduced"],
        name == prefer
    )
)

POLICIES["SelectedTop4"] = POLICIES[chosen]

EVAL_POLICIES = [
    "FP32",
    "AMP",
    "Top2",
    "Top3",
    "SelectedTop4"
]

print("Calibration scores:", scores)
print("Chosen candidate:", chosen)
print(
    "Frozen Top4 policy:",
    POLICIES["SelectedTop4"]
)

if scores[chosen]["rescues"] == 0:
    print(
        "WARNING: Neither Top4 candidate "
        "rescued calibration failures"
    )

# ============================================================
# 8. OFFICIAL TEST: NUMERICAL STRESS
# ============================================================

print(
    "\n=== FINAL STRESS EVALUATION: TEST ONLY ===",
    flush=True
)

stress_rows = []

for block in range(1, 7):

    for kind, value in TEST_STRESSES:

        for batch_idx, x in enumerate(test_stress_batches):

            outcome = {
                policy: finite(
                    run(
                        x,
                        policy,
                        block,
                        kind,
                        value
                    )
                )
                for policy in EVAL_POLICIES
            }

            for policy in EVAL_POLICIES:

                stress_rows.append({
                    "block": block,
                    "kind": kind,
                    "value": value,
                    "batch": batch_idx,
                    "policy": policy,
                    "fp32_finite": outcome["FP32"],
                    "amp_finite": outcome["AMP"],
                    "policy_finite": outcome[policy],
                })

        print(
            "Block",
            block,
            kind,
            value,
            "completed",
            flush=True
        )

save_csv(
    "exp17_stress_cases.csv",
    stress_rows
)

# ============================================================
# 9. SUMMARIZE STRESS RESULTS
# ============================================================

summary_rows = []

for policy in EVAL_POLICIES:

    cases = [
        r for r in stress_rows
        if r["policy"] == policy
    ]

    eligible = [
        r for r in cases
        if r["fp32_finite"]
    ]

    amp_bad = sum(
        not r["amp_finite"]
        for r in eligible
    )

    policy_bad = sum(
        not r["policy_finite"]
        for r in eligible
    )

    rescued = sum(
        not r["amp_finite"]
        and r["policy_finite"]
        for r in eligible
    )

    introduced = sum(
        r["amp_finite"]
        and not r["policy_finite"]
        for r in eligible
    )

    row = {
        "policy": policy,
        "total_cases": len(cases),
        "eligible_fp32_finite_cases": len(eligible),
        "amp_failures": amp_bad,
        "policy_failures": policy_bad,
        "rescued": rescued,
        "introduced": introduced,
        "failure_rate": (
            policy_bad / len(eligible)
            if eligible
            else float("nan")
        ),
    }

    summary_rows.append(row)

    print(
        "Stress summary:",
        row,
        flush=True
    )

save_csv(
    "exp17_stress_summary.csv",
    summary_rows
)

# ============================================================
# 10. OFFICIAL TEST: NEXT-TOKEN PERPLEXITY
# ============================================================

print(
    "\n=== FINAL QUALITY EVALUATION: TEST ONLY ===",
    flush=True
)

quality = {
    name: {
        "loss_sum": 0.0,
        "sq_error": 0.0,
        "n_logits": 0,
        "matches": 0,
        "n_tokens": 0,
        "bad_batches": 0
    }
    for name in EVAL_POLICIES
}

for batch_idx, x in enumerate(quality_batches):

    ref = run(x, "FP32")

    if not finite(ref):
        raise RuntimeError(
            "Full FP32 failed on ordinary test text"
        )

    labels = x[:, 1:].reshape(-1)
    ref_top = ref.argmax(dim=-1)

    for policy in EVAL_POLICIES:

        y = (
            ref
            if policy == "FP32"
            else run(x, policy)
        )

        q = quality[policy]

        if not finite(y):
            q["bad_batches"] += 1
            continue

        q["loss_sum"] += F.cross_entropy(
            y.reshape(-1, y.size(-1)),
            labels,
            reduction="sum"
        ).item()

        q["sq_error"] += (
            (y - ref).square().sum().item()
        )

        q["n_logits"] += y.numel()

        q["matches"] += int(
            (
                y.argmax(dim=-1) == ref_top
            ).sum().item()
        )

        q["n_tokens"] += labels.numel()

    if (batch_idx + 1) % 16 == 0:

        print(
            "Quality batches:",
            batch_idx + 1,
            "/",
            len(quality_batches),
            flush=True
        )

quality_rows = []

for policy, q in quality.items():

    complete = (
        q["bad_batches"] == 0
        and q["n_tokens"] > 0
    )

    nll = (
        q["loss_sum"] / q["n_tokens"]
        if complete
        else float("nan")
    )

    row = {
        "policy": policy,
        "bad_batches": q["bad_batches"],
        "evaluated_tokens": q["n_tokens"],
        "nll": nll,
        "ppl": (
            math.exp(nll)
            if complete
            else float("nan")
        ),
        "logit_rmse": (
            math.sqrt(
                q["sq_error"] / q["n_logits"]
            )
            if complete
            else float("nan")
        ),
        "top1_agreement": (
            q["matches"] / q["n_tokens"]
            if complete
            else float("nan")
        ),
    }

    quality_rows.append(row)

    print(
        "Quality:",
        row,
        flush=True
    )

save_csv(
    "exp17_quality.csv",
    quality_rows
)

# ============================================================
# 11. END-TO-END GPU TIMING AND MEMORY
# ============================================================

print(
    "\n=== FINAL LATENCY AND MEMORY BENCHMARK ===",
    flush=True
)

timing_rows = []

for bs, seq_len in TIMING_SHAPES:

    start = TIMING_START_TOKEN

    x = test_ids[
        start:start + bs * seq_len
    ].reshape(
        bs,
        seq_len
    ).to(DEVICE)

    times = {
        policy: []
        for policy in EVAL_POLICIES
    }

    # Warm up each policy.
    for policy in EVAL_POLICIES:

        for _ in range(TIMING_WARMUPS):

            _ = run(
                x,
                policy,
                fp32_logits=False
            )

    torch.cuda.synchronize()

    # Alternate the execution order.
    for repetition in range(TIMING_REPEATS):

        order = list(EVAL_POLICIES)

        if repetition % 2:
            order.reverse()

        for policy in order:

            torch.cuda.synchronize()

            t0 = time.perf_counter()

            y = run(
                x,
                policy,
                fp32_logits=False
            )

            torch.cuda.synchronize()

            times[policy].append(
                (
                    time.perf_counter() - t0
                ) * 1000
            )

            del y

    # Peak GPU allocation.
    memory = {}

    for policy in EVAL_POLICIES:

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        y = run(
            x,
            policy,
            fp32_logits=False
        )

        torch.cuda.synchronize()

        memory[policy] = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        del y

    amp_median = statistics.median(
        times["AMP"]
    )

    fp32_median = statistics.median(
        times["FP32"]
    )

    for policy in EVAL_POLICIES:

        values = sorted(times[policy])
        median = statistics.median(values)

        row = {
            "batch_size": bs,
            "seq_len": seq_len,
            "tokens_per_forward": bs * seq_len,
            "policy": policy,
            "median_ms": median,
            "p10_ms": values[
                int(0.1 * (len(values) - 1))
            ],
            "p90_ms": values[
                int(0.9 * (len(values) - 1))
            ],
            "ratio_vs_amp": median / amp_median,
            "speedup_vs_fp32": fp32_median / median,
            "peak_allocated_mib": memory[policy],
        }

        timing_rows.append(row)

        print(
            "Timing:",
            row,
            flush=True
        )

save_csv(
    "exp17_timing.csv",
    timing_rows
)

# ============================================================
# 12. CLEAN UP AND FINISH
# ============================================================

for hook in hooks:
    hook.remove()

for name, module in modules.items():
    module.forward = originals[name]

print(
    "\nEXPERIMENT 17 COMPLETED",
    flush=True
)

print(
    "Selected Top4:",
    chosen
)
