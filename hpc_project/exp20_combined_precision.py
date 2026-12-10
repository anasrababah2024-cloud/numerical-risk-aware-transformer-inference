#!/usr/bin/env python3
"""Experiment 20: joint attention-score and MLP precision protection."""

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# 1. MODEL AND EXPERIMENT CONFIGURATION
# ============================================================

MODEL = "./models/distilgpt2"
VALID = "wiki.valid.tokens"
TEST = "wiki.test.tokens"

# Previously calibrated MLP blocks. DO NOT recalibrate here.
TOP4 = {2, 3, 5, 6}

STRESSES = (
    [("normal", 0.0)]
    + [("offset", float(v)) for v in (30, 60, 90, 120, 150)]
    + [("scale", 16.0)]
)

POLICIES = [
    "FP32",
    "AMP",
    "MLP_TOP4",
    "ATT_SCORE_ALL",
    "COMBINED",
    "ATT_FULL_ALL",
    "COMBINED_FULL_ATT",
]

SCORE_POLICIES = {"ATT_SCORE_ALL", "COMBINED"}
FULL_ATT_POLICIES = {"ATT_FULL_ALL", "COMBINED_FULL_ATT"}
MLP_POLICIES = {"MLP_TOP4", "COMBINED", "COMBINED_FULL_ATT"}


# ============================================================
# 2. NUMERICAL HELPERS
# ============================================================

def is_finite(t):
    return bool(torch.isfinite(t).all().item())


def bad_count(t):
    return int((~torch.isfinite(t)).sum().item())


def error(t, ref):
    if not (is_finite(t) and is_finite(ref)):
        return float("nan")

    return float(
        (t.float() - ref.float()).square().mean().sqrt().item()
    )


def save(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("Saved", path, len(rows), "rows", flush=True)


# ============================================================
# 3. LOAD MODEL AND INSTALL PRECISION CONTROLS
# ============================================================

class Testbed:

    def __init__(self):

        if not torch.cuda.is_available():
            raise RuntimeError("Submit this job on a CUDA GPU node")

        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False

        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        print("PyTorch:", torch.__version__, flush=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            local_files_only=True,
            attn_implementation="eager"
        ).float().cuda().eval()

        self.model.config.use_cache = False

        assert self.model.config._attn_implementation == "eager"
        assert len(self.model.transformer.h) == 6

        assert not any(
            b.attn.reorder_and_upcast_attn
            for b in self.model.transformer.h
        )

        assert not any(
            b.attn.is_cross_attention
            for b in self.model.transformer.h
        )

        self.tok = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True
        )

        self.token_cache = {}

        self.state = dict(
            policy="AMP",
            target=2,
            location="attention",
            kind="normal",
            value=0.0,
            trace=False
        )

        self.trace = {}
        self.custom_attention_calls = 0
        self.handles = []
        self.original_attn = {}
        self.original_mlp = {}

        self.install()

    def install(self):

        for idx, block in enumerate(
            self.model.transformer.h, start=1
        ):

            if block.attn.layer_idx != idx - 1:
                raise RuntimeError("Unexpected attention block ID")

            old_attn = block.attn.forward
            old_proj = block.mlp.c_proj.forward

            self.original_attn[idx] = old_attn
            self.original_mlp[idx] = old_proj

            # ------------------------------------------------
            # Apply stress to one attention or MLP input.
            # ------------------------------------------------

            def make_stress_hook(bid, location):

                def hook(module, args):

                    s = self.state

                    if (
                        s["target"] != bid
                        or s["location"] != location
                        or s["kind"] == "normal"
                    ):
                        return None

                    x = args[0]

                    if s["kind"] == "offset":
                        x = x.float() + s["value"]

                    elif s["kind"] == "scale":
                        x = x.float() * s["value"]

                    else:
                        raise ValueError(s["kind"])

                    return (x,) + tuple(args[1:])

                return hook

            self.handles.append(
                block.attn.register_forward_pre_hook(
                    make_stress_hook(idx, "attention")
                )
            )

            self.handles.append(
                block.mlp.register_forward_pre_hook(
                    make_stress_hook(idx, "mlp")
                )
            )

            # ------------------------------------------------
            # Attention precision controller
            # ------------------------------------------------

            def make_attn_wrapper(original, module):

                def wrapped(*args, **kwargs):

                    if self.state["policy"] in FULL_ATT_POLICIES:

                        with torch.autocast(
                            "cuda", enabled=False
                        ):
                            return original(
                                args[0].float(),
                                *args[1:],
                                **kwargs
                            )

                    if self.state["policy"] in SCORE_POLICIES:

                        return self.custom_attention(
                            module, args, kwargs
                        )

                    return original(*args, **kwargs)

                return wrapped

            # ------------------------------------------------
            # Frozen MLP Top-4 controller
            # ------------------------------------------------

            def make_mlp_wrapper(original, bid):

                def wrapped(*args, **kwargs):

                    if (
                        self.state["policy"] in MLP_POLICIES
                        and bid in TOP4
                    ):

                        with torch.autocast(
                            "cuda", enabled=False
                        ):
                            return original(
                                args[0].float(),
                                *args[1:],
                                **kwargs
                            )

                    return original(*args, **kwargs)

                return wrapped

            block.attn.forward = make_attn_wrapper(
                old_attn, block.attn
            )

            block.mlp.c_proj.forward = make_mlp_wrapper(
                old_proj, idx
            )

            # ------------------------------------------------
            # Stage diagnostics for remaining failures
            # ------------------------------------------------

            def make_trace_hook(bid, name):

                def hook(module, args, output):

                    if (
                        self.state["trace"]
                        and self.state["target"] == bid
                    ):
                        self.trace[name] = bad_count(output)

                return hook

            self.handles.append(
                block.attn.c_proj.register_forward_hook(
                    make_trace_hook(idx, "att_output_projection")
                )
            )

            self.handles.append(
                block.mlp.c_proj.register_forward_hook(
                    make_trace_hook(idx, "mlp_output_projection")
                )
            )

    # ========================================================
    # 4. ATTENTION SCORE AND SOFTMAX FP32 PROTECTION
    # ========================================================

    def custom_attention(self, module, args, kwargs):

        self.custom_attention_calls += 1

        hidden = args[0]

        mask = kwargs.get(
            "attention_mask",
            args[2] if len(args) > 2 else None
        )

        cache = kwargs.get(
            "past_key_values",
            args[1] if len(args) > 1 else None
        )

        if cache is not None:
            raise RuntimeError(
                "Cached attention is not supported"
            )

        # Q, K, V still use the normal AMP policy.
        q, k, v = module.c_attn(hidden).split(
            module.split_size, dim=-1
        )

        b, seq, _ = q.shape

        q = q.reshape(
            b, seq, module.num_heads, module.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            b, seq, module.num_heads, module.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            b, seq, module.num_heads, module.head_dim
        ).transpose(1, 2)

        # FP32: QK multiplication, scaling, mask, softmax.
        with torch.autocast("cuda", enabled=False):

            raw = torch.matmul(
                q.float(),
                k.float().transpose(-1, -2)
            )

            scores = raw * module.scaling

            if mask is not None:
                scores = scores + mask.float()

            p32 = F.softmax(scores, dim=-1)

        # Return probabilities to V's dtype for A @ V.
        p = F.dropout(
            p32.to(v.dtype),
            p=module.attn_dropout.p,
            training=module.training
        )

        context = torch.matmul(p, v).transpose(1, 2)

        if (
            self.state["trace"]
            and module.layer_idx + 1 == self.state["target"]
        ):

            self.trace.update({
                "q_nonfinite": bad_count(q),
                "k_nonfinite": bad_count(k),
                "v_nonfinite": bad_count(v),
                "raw_qk_fp32_nonfinite": bad_count(raw),
                "softmax_fp32_nonfinite": bad_count(p32),
                "probabilities_after_cast_nonfinite": bad_count(p),
                "context_nonfinite": bad_count(context),
            })

        context = context.reshape(
            *context.shape[:-2], -1
        ).contiguous()

        out = module.resid_dropout(
            module.c_proj(context)
        )

        return out, p

    # ========================================================
    # 5. LOAD IDENTICAL TOKEN SUBSETS
    # ========================================================

    def ids(self, name):

        if name not in self.token_cache:

            text = Path(name).read_text(
                encoding="utf-8"
            )

            self.token_cache[name] = self.tok(
                text,
                return_tensors="pt",
                add_special_tokens=False,
                verbose=False
            )["input_ids"][0]

        return self.token_cache[name]

    def batches(
        self, name, start, count,
        bsize=2, length=128
    ):

        n = count * bsize * length
        ids = self.ids(name)

        if ids.numel() < start + n:
            raise RuntimeError(
                f"Insufficient tokens in {name}"
            )

        return list(
            ids[start:start+n]
            .reshape(count, bsize, length)
            .cuda()
        )

    # ========================================================
    # 6. FORWARD PASS
    # ========================================================

    @torch.inference_mode()
    def run(
        self, x, policy,
        target=2,
        location="attention",
        kind="normal",
        value=0.0,
        trace=False
    ):

        self.state.update(
            policy=policy,
            target=target,
            location=location,
            kind=kind,
            value=value,
            trace=trace
        )

        self.trace = {}

        before = self.custom_attention_calls

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=(policy != "FP32")
        ):

            logits = self.model(
                x,
                use_cache=False,
                return_dict=True
            ).logits

        expected = (
            6 if policy in SCORE_POLICIES else 0
        )

        if self.custom_attention_calls - before != expected:
            raise RuntimeError(
                "Attention replacement call count mismatch"
            )

        return logits, dict(self.trace)

    def close(self):

        for h in self.handles:
            h.remove()

        for idx, b in enumerate(
            self.model.transformer.h, start=1
        ):

            b.attn.forward = self.original_attn[idx]
            b.mlp.c_proj.forward = self.original_mlp[idx]


# ============================================================
# 7. ROBUSTNESS EVALUATION
# ============================================================

def cases(t, mode, out):

    if mode == "smoke":

        configs = [
            (
                "smoke", TEST, 64000, 1,
                [2, 3],
                [
                    ("offset", 60.0),
                    ("offset", 90.0)
                ]
            )
        ]

    else:

        configs = [
            (
                "calibration", VALID, 12000, 3,
                range(1, 7), STRESSES
            ),
            (
                "evaluation", TEST, 64000, 4,
                range(1, 7), STRESSES
            )
        ]

    rows = []
    diagnoses = []

    for split, file, start, count, blocks, stresses in configs:

        data = t.batches(file, start, count)

        for location in ("attention", "mlp"):

            for block in blocks:

                print(
                    "Processing", split,
                    location, block,
                    flush=True
                )

                for kind, val in stresses:

                    for batch_no, x in enumerate(data):

                        ref, _ = t.run(
                            x, "FP32",
                            block, location, kind, val
                        )

                        amp, _ = t.run(
                            x, "AMP",
                            block, location, kind, val
                        )

                        if not is_finite(ref):
                            raise RuntimeError(
                                "Non-finite FP32 reference"
                            )

                        for policy in POLICIES:

                            if policy == "FP32":
                                y, trace = ref, {}

                            elif policy == "AMP":
                                y, trace = amp, {}

                            else:
                                y, trace = t.run(
                                    x, policy,
                                    block, location, kind, val,
                                    trace=(policy == "COMBINED")
                                )

                            rescued = int(
                                not is_finite(amp)
                                and is_finite(y)
                            )

                            introduced = int(
                                is_finite(amp)
                                and not is_finite(y)
                            )

                            rows.append(dict(
                                split=split,
                                location=location,
                                block=block,
                                kind=kind,
                                value=val,
                                batch=batch_no,
                                policy=policy,
                                amp_finite=int(is_finite(amp)),
                                finite=int(is_finite(y)),
                                nonfinite_logits=bad_count(y),
                                rescued=rescued,
                                introduced=introduced,
                                rmse_vs_fp32=error(y, ref)
                            ))

                            if policy == "COMBINED":

                                diagnoses.append(dict(
                                    split=split,
                                    location=location,
                                    block=block,
                                    kind=kind,
                                    value=val,
                                    batch=batch_no,
                                    combined_finite=int(is_finite(y)),
                                    **trace
                                ))

                            if policy not in ("FP32", "AMP"):
                                del y

                        del ref, amp

        # Preserve partial results after each split.
        save(out / "exp20_cases.csv", rows)
        save(out / "exp20_stages.csv", diagnoses)

    # ========================================================
    # 8. ROBUSTNESS SUMMARY
    # ========================================================

    summary = []

    for split in sorted(set(r["split"] for r in rows)):

        for loc in ("attention", "mlp"):

            for policy in POLICIES:

                group = [
                    r for r in rows
                    if (
                        r["split"] == split
                        and r["location"] == loc
                        and r["policy"] == policy
                    )
                ]

                finite_err = [
                    r["rmse_vs_fp32"]
                    for r in group
                    if math.isfinite(r["rmse_vs_fp32"])
                ]

                summary.append(dict(
                    split=split,
                    location=loc,
                    policy=policy,
                    cases=len(group),
                    amp_failures=sum(
                        1-r["amp_finite"] for r in group
                    ),
                    failures=sum(
                        1-r["finite"] for r in group
                    ),
                    rescued=sum(
                        r["rescued"] for r in group
                    ),
                    introduced=sum(
                        r["introduced"] for r in group
                    ),
                    mean_finite_rmse=(
                        statistics.mean(finite_err)
                        if finite_err else float("nan")
                    ),
                    rmse_cases=len(finite_err)
                ))

    save(out / "exp20_summary.csv", summary)

    for r in summary:
        print("SUMMARY", r, flush=True)


# ============================================================
# 9. ORDINARY-TEXT QUALITY EVALUATION
# ============================================================

def quality(t, out):

    # 256 sequences × 128 tokens = 32,512 targets.
    batches = t.batches(
        TEST, 0, 32,
        bsize=8,
        length=128
    )

    totals = {
        p: dict(
            loss=0.0,
            tokens=0,
            sqerr=0.0,
            elements=0,
            agree=0,
            preds=0,
            bad=0
        )
        for p in POLICIES
    }

    for n, x in enumerate(batches):

        ref, _ = t.run(x, "FP32")
        target = x[:, 1:].contiguous()

        for policy in POLICIES:

            y = (
                ref if policy == "FP32"
                else t.run(x, policy)[0]
            )

            a = totals[policy]

            if not is_finite(y):
                a["bad"] += 1
                continue

            z = y[:, :-1, :].float()

            a["loss"] += F.cross_entropy(
                z.reshape(-1, z.size(-1)),
                target.reshape(-1),
                reduction="sum"
            ).item()

            a["tokens"] += target.numel()

            a["sqerr"] += (
                (y.float() - ref.float())
                .square().sum().item()
            )

            a["elements"] += y.numel()

            a["agree"] += (
                z.argmax(-1)
                == ref[:, :-1, :].argmax(-1)
            ).sum().item()

            a["preds"] += target.numel()

        if (n + 1) % 8 == 0:
            print(
                "Quality batches:",
                n + 1, "/", len(batches),
                flush=True
            )

    rows = []

    for p, v in totals.items():

        rows.append(dict(
            policy=p,
            targets=v["tokens"],
            nonfinite_batches=v["bad"],
            perplexity=(
                math.exp(v["loss"] / v["tokens"])
                if v["tokens"] else float("nan")
            ),
            logit_rmse=(
                math.sqrt(v["sqerr"] / v["elements"])
                if v["elements"] else float("nan")
            ),
            top1_agreement=(
                v["agree"] / v["preds"]
                if v["preds"] else float("nan")
            )
        ))

    save(out / "exp20_quality.csv", rows)

    for r in rows:
        print("QUALITY", r, flush=True)


# ============================================================
# 10. FULL-MODEL GPU TIMING
# ============================================================

def timing(t, out, warmup, repeats):

    rows = []

    for b, length in [
        (2, 128),
        (16, 512)
    ]:

        x = t.batches(
            TEST, 64000, 1,
            bsize=b, length=length
        )[0]

        for policy in POLICIES:

            for _ in range(warmup):
                t.run(x, policy)

            torch.cuda.synchronize()

            samples = []

            for _ in range(repeats):

                torch.cuda.synchronize()
                start = time.perf_counter()

                y, _ = t.run(x, policy)

                torch.cuda.synchronize()

                samples.append(
                    1000 * (time.perf_counter() - start)
                )

                del y

            torch.cuda.reset_peak_memory_stats()

            y, _ = t.run(x, policy)

            torch.cuda.synchronize()

            row = dict(
                workload=f"{b}x{length}",
                policy=policy,
                median_ms=statistics.median(samples),
                mean_ms=statistics.mean(samples),
                peak_allocated_mib=(
                    torch.cuda.max_memory_allocated()
                    / 1048576
                ),
                finite_normal=int(is_finite(y)),
                warmup=warmup,
                repeats=repeats
            )

            rows.append(row)

            print("TIMING", row, flush=True)

            del y

        save(out / "exp20_timing.csv", rows)


# ============================================================
# 11. MAIN
# ============================================================

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke"
    )

    p.add_argument(
        "--outdir",
        default="exp20_results"
    )

    p.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    p.add_argument(
        "--repeats",
        type=int,
        default=30
    )

    a = p.parse_args()

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    t = Testbed()

    try:

        x = t.batches(TEST, 64000, 1)[0]

        y, _ = t.run(x, "AMP")

        assert is_finite(y), (
            "Normal-input AMP unexpectedly non-finite"
        )

        y, _ = t.run(
            x, "COMBINED", trace=True
        )

        assert is_finite(y), (
            "Normal-input COMBINED unexpectedly non-finite"
        )

        print(
            "Normal-input and attention interception checks passed",
            flush=True
        )

        cases(t, a.mode, out)

        if a.mode == "full":

            quality(t, out)

            timing(
                t, out,
                a.warmup,
                a.repeats
            )

    finally:
        t.close()

    print(
        "EXPERIMENT 20",
        a.mode.upper(),
        "COMPLETED",
        flush=True
    )


if __name__ == "__main__":
    main()
