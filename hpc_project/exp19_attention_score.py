#!/usr/bin/env python3
"""Experiment 19: locate attention overflow and test FP32 protection.

Run:
    python -u exp19_attention_score.py --mode smoke
    python -u exp19_attention_score.py --mode full
"""

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================
# 1. EXPERIMENT SETTINGS
# ============================================================

MODEL = "./models/distilgpt2"
VALID = "wiki.valid.tokens"
TEST = "wiki.test.tokens"

BATCH, SEQLEN = 2, 128
CAL_START, EVAL_START = 12000, 64000

# Frozen MLP policy from our previous experiments.
TOP4_BLOCKS = {2, 3, 5, 6}

STRESSES = (
    [("normal", 0.0)]
    + [("offset", float(v)) for v in (30, 60, 90, 120, 150)]
    + [("scale", 16.0)]
)

POLICIES = [
    "FP32",
    "AMP",
    "REPLAY_AMP",
    "SOFTMAX_FP32_ONLY",
    "SCORES_FP32_CASTBACK",
    "SCORES_SOFTMAX_FP32",
    "ATT_FULL_FP32",
    "TOP4",
]

# ============================================================
# 2. NUMERICAL MEASUREMENT HELPERS
# ============================================================

def finite(x):
    return bool(torch.isfinite(x).all().item())


def nbad(x):
    return int((~torch.isfinite(x)).sum().item())


def summary_stats(x):
    isfinite = torch.isfinite(x)

    mx = (
        x.detach()
        .float()
        .abs()
        .masked_fill(~isfinite, 0)
        .max()
        .item()
    )

    return {
        "dtype": str(x.dtype),
        "nonfinite": nbad(x),
        "nan": int(torch.isnan(x).sum().item()),
        "inf": int(torch.isinf(x).sum().item()),
        "maximum_finite_abs": float(mx),
    }


def rmse(x, y):
    if not (finite(x) and finite(y)):
        return float("nan")

    return float(
        (x.float() - y.float())
        .square()
        .mean()
        .sqrt()
        .item()
    )


def write_rows(path, rows):
    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        w.writeheader()
        w.writerows(rows)

    print("Saved", path, "rows:", len(rows), flush=True)


# ============================================================
# 3. LOAD MODEL AND INSTALL INSTRUMENTATION
# ============================================================

class Experiment:

    def __init__(self):
        assert torch.cuda.is_available(), (
            "A V100 CUDA node is required"
        )

        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False

        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "Torch:", torch.__version__,
            "Transformers:", transformers.__version__
        )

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

        self.tok = AutoTokenizer.from_pretrained(
            MODEL, local_files_only=True
        )

        self.state = dict(
            block=2,
            kind="normal",
            value=0.0,
            policy="AMP",
            trace=False
        )

        self.probe = {}
        self.hooks = []
        self.original_attention = {}
        self.original_mlp = {}

        self.install()

    def install(self):

        for idx, blk in enumerate(
            self.model.transformer.h, start=1
        ):

            attn = blk.attn
            orig = attn.forward
            self.original_attention[idx] = orig

            # Apply the same attention-input stress as Exp 18.
            def make_stress(i):

                def hook(mod, inputs):
                    s = self.state

                    if (
                        s["block"] != i
                        or s["kind"] == "normal"
                    ):
                        return None

                    x = inputs[0]

                    if s["kind"] == "offset":
                        x = x.float() + s["value"]

                    elif s["kind"] == "scale":
                        x = x.float() * s["value"]

                    else:
                        raise ValueError(s["kind"])

                    return (x,) + tuple(inputs[1:])

                return hook

            self.hooks.append(
                attn.register_forward_pre_hook(
                    make_stress(idx)
                )
            )

            # Replace only the targeted block's attention path.
            def make_forward(i, module, original):

                def wrapped(*args, **kwargs):
                    s = self.state

                    if s["block"] != i:
                        return original(*args, **kwargs)

                    if s["policy"] in (
                        "FP32", "AMP", "TOP4"
                    ):
                        out = original(*args, **kwargs)

                    else:
                        out = self.custom_attention(
                            module, s["policy"], args, kwargs
                        )

                    if (
                        s["trace"]
                        and s["policy"] == "AMP"
                    ):
                        self.probe_attention(
                            module, args, kwargs, out
                        )

                    return out

                return wrapped

            attn.forward = make_forward(
                idx, attn, orig
            )

            # Keep the previous Top-4 MLP policy unchanged.
            if idx in TOP4_BLOCKS:

                proj = blk.mlp.c_proj
                old = proj.forward
                self.original_mlp[idx] = old

                def make_mlp_forward(original):

                    def wrapped(*args, **kwargs):

                        if self.state["policy"] == "TOP4":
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

                proj.forward = make_mlp_forward(old)

    # ========================================================
    # 4. EXTRACT ATTENTION INPUTS AND BUILD Q, K, V
    # ========================================================

    def inputs(self, args, kwargs):
        hidden = args[0]

        cache = kwargs.get(
            "past_key_values",
            args[1] if len(args) > 1 else None
        )

        mask = kwargs.get(
            "attention_mask",
            args[2] if len(args) > 2 else None
        )

        encoder = kwargs.get(
            "encoder_hidden_states", None
        )

        if cache is not None or encoder is not None:
            raise RuntimeError(
                "Only uncached self-attention is supported"
            )

        return hidden, mask

    @staticmethod
    def qkv(attn, hidden):

        q, k, v = attn.c_attn(hidden).split(
            attn.split_size, dim=-1
        )

        def heads(x):
            b, t, _ = x.shape

            return x.reshape(
                b, t, attn.num_heads, attn.head_dim
            ).transpose(1, 2)

        return heads(q), heads(k), heads(v)

    # ========================================================
    # 5. SELECTIVE FP32 ATTENTION IMPLEMENTATION
    # ========================================================

    def custom_attention(self, attn, policy, args, kwargs):

        x, mask = self.inputs(args, kwargs)

        # Policy A: execute the entire attention in FP32.
        if policy == "ATT_FULL_FP32":

            with torch.autocast("cuda", enabled=False):

                q, k, v = self.qkv(attn, x.float())

                score = torch.matmul(
                    q, k.transpose(-1, -2)
                ) * attn.scaling

                if mask is not None:
                    score = score + mask.float()

                p = torch.softmax(score, dim=-1)
                p = p.to(v.dtype)

                context = torch.matmul(
                    p, v
                ).transpose(1, 2)

                context = context.reshape(
                    *context.shape[:-2], -1
                ).contiguous()

                out = attn.resid_dropout(
                    attn.c_proj(context)
                )

                return out, p

        # Other policies preserve AMP QKV projections.
        q, k, v = self.qkv(attn, x)

        # Policy B: compute QK scores in FP32.
        if policy in (
            "SCORES_FP32_CASTBACK",
            "SCORES_SOFTMAX_FP32"
        ):

            with torch.autocast("cuda", enabled=False):

                raw = torch.matmul(
                    q.float(),
                    k.float().transpose(-1, -2)
                )

            # Intentional cast-back diagnostic.
            if policy == "SCORES_FP32_CASTBACK":
                raw = raw.to(q.dtype)

        else:

            raw = torch.matmul(
                q, k.transpose(-1, -2)
            )

        scores = raw * attn.scaling

        if mask is not None:
            scores = scores + mask

        # Policy C: softmax in FP32.
        if policy in (
            "SOFTMAX_FP32_ONLY",
            "SCORES_SOFTMAX_FP32"
        ):

            with torch.autocast("cuda", enabled=False):
                probs = torch.softmax(
                    scores.float(), dim=-1
                )

        else:
            probs = torch.softmax(
                scores, dim=-1
            )

        # Restore the original value-multiplication dtype.
        probs = probs.to(v.dtype)

        probs = attn.attn_dropout(probs)

        context = torch.matmul(
            probs, v
        ).transpose(1, 2)

        context = context.reshape(
            *context.shape[:-2], -1
        ).contiguous()

        return (
            attn.resid_dropout(attn.c_proj(context)),
            probs
        )

    # ========================================================
    # 6. MEASURE FP16 AND FP32 ATTENTION SCORES
    # ========================================================

    def probe_attention(
        self, attn, args, kwargs, actual_output
    ):

        # Both calculations use identical AMP-generated Q/K.
        x, mask = self.inputs(args, kwargs)
        q, k, v = self.qkv(attn, x)

        raw16 = torch.matmul(
            q, k.transpose(-1, -2)
        )

        scaled16 = raw16 * attn.scaling

        masked16 = (
            scaled16 + mask
            if mask is not None
            else scaled16
        )

        p16 = torch.softmax(
            masked16, dim=-1
        ).to(v.dtype)

        with torch.autocast("cuda", enabled=False):

            raw32 = torch.matmul(
                q.float(),
                k.float().transpose(-1, -2)
            )

            scaled32 = raw32 * attn.scaling

            masked32 = (
                scaled32 + mask.float()
                if mask is not None
                else scaled32
            )

            p32 = torch.softmax(
                masked32, dim=-1
            )

        stage_tensors = dict(
            q=q,
            k=k,
            v=v,
            raw_score_fp16=raw16,
            scaled_score_fp16=scaled16,
            masked_score_fp16=masked16,
            attention_probs_actual=actual_output[1],
            attn_output_actual=actual_output[0],
            raw_score_fp32_same_qk=raw32,
            scaled_score_fp32_same_qk=scaled32,
            masked_score_fp32_same_qk=masked32,
            softmax_fp32_same_qk=p32
        )

        statuses = {
            name: summary_stats(t)
            for name, t in stage_tensors.items()
        }

        # A causal mask may intentionally use very negative
        # or non-finite sentinel values. Do not count those
        # mask entries as arithmetic overflow.
        order = [
            "q",
            "k",
            "v",
            "raw_score_fp16",
            "scaled_score_fp16",
            "attention_probs_actual",
            "attn_output_actual"
        ]

        first = next(
            (
                s for s in order
                if statuses[s]["nonfinite"] > 0
            ),
            "none_observed"
        )

        actual_probs = actual_output[1]

        self.probe = dict(
            stages=statuses,
            first=first,

            finite_status_equal=(
                finite(actual_probs) == finite(p16)
            ),

            prob_diff=(
                float(
                    (
                        actual_probs.float()
                        - p16.float()
                    ).abs().max().item()
                )
                if finite(actual_probs) and finite(p16)
                else float("nan")
            ),

            mask_dtype=(
                str(mask.dtype)
                if mask is not None
                else "none"
            )
        )

    # ========================================================
    # 7. EXECUTE ONE PRECISION POLICY
    # ========================================================

    @torch.inference_mode()
    def run(
        self, tokens, block, kind, value,
        policy, trace=False
    ):

        self.state.update(
            block=block,
            kind=kind,
            value=value,
            policy=policy,
            trace=trace
        )

        self.probe = {}

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=(policy != "FP32")
        ):

            y = self.model(
                tokens,
                use_cache=False,
                return_dict=True
            ).logits

        if trace and not self.probe:
            raise RuntimeError("AMP probe hook failed")

        return y, self.probe

    # ========================================================
    # 8. LOAD DATA AND VALIDATE IMPLEMENTATION
    # ========================================================

    def get_batches(self, filename, start, count):

        ids = self.tok(
            Path(filename).read_text(encoding="utf-8"),
            return_tensors="pt",
            add_special_tokens=False,
            verbose=False
        )["input_ids"][0]

        n = count * BATCH * SEQLEN

        if start + n > len(ids):
            raise RuntimeError(
                f"Not enough text tokens in {filename}"
            )

        return list(
            ids[start:start+n]
            .reshape(count, BATCH, SEQLEN)
            .cuda()
        )

    def replay_check(self, x):

        for kind, val in [
            ("normal", 0.0),
            ("offset", 60.0)
        ]:

            ref, _ = self.run(
                x, 2, kind, val, "AMP"
            )

            rep, _ = self.run(
                x, 2, kind, val, "REPLAY_AMP"
            )

            if finite(ref) != finite(rep):
                raise RuntimeError(
                    "Replay differs from AMP in finiteness"
                )

            if finite(ref) and not torch.allclose(
                ref.float(),
                rep.float(),
                atol=0.02,
                rtol=0.02
            ):
                raise RuntimeError(
                    "Replay differs from original eager AMP"
                )

            print(
                "Replay passed:", kind, val,
                flush=True
            )

    def close(self):

        for h in self.hooks:
            h.remove()

        for i, blk in enumerate(
            self.model.transformer.h, start=1
        ):

            blk.attn.forward = self.original_attention[i]

            if i in self.original_mlp:
                blk.mlp.c_proj.forward = self.original_mlp[i]


# ============================================================
# 9. RUN ROBUSTNESS AND STAGE DIAGNOSTICS
# ============================================================

def run_cases(e, mode, out):

    if mode == "smoke":

        experiments = [
            (
                "evaluation",
                [2],
                [("offset", 60.0)],
                e.get_batches(TEST, EVAL_START, 1)
            )
        ]

        prefix = "exp19_smoke"

    else:

        experiments = [
            (
                "calibration",
                range(1, 7),
                STRESSES,
                e.get_batches(VALID, CAL_START, 3)
            ),
            (
                "evaluation",
                range(1, 7),
                STRESSES,
                e.get_batches(TEST, EVAL_START, 4)
            )
        ]

        prefix = "exp19"

    rows, stages = [], []

    for split, blocks, stresses, batches in experiments:

        for block in blocks:

            print(
                "Processing:", split,
                "block:", block,
                flush=True
            )

            for kind, val in stresses:

                for batch_idx, x in enumerate(batches):

                    fp, _ = e.run(
                        x, block, kind, val, "FP32"
                    )

                    amp, diag = e.run(
                        x, block, kind, val,
                        "AMP", trace=True
                    )

                    # Stop if the diagnostic reconstruction
                    # does not agree with the original attention.
                    if (
                        not diag["finite_status_equal"]
                        or (
                            math.isfinite(diag["prob_diff"])
                            and diag["prob_diff"] > 0.05
                        )
                    ):
                        raise RuntimeError(
                            "AMP stage probe failed validation"
                        )

                    for name, stat in diag["stages"].items():

                        stages.append(
                            dict(
                                split=split,
                                block=block,
                                kind=kind,
                                value=val,
                                batch=batch_idx,
                                stage=name,
                                **stat,
                                first_observed_bad_stage=diag["first"],
                                mask_dtype=diag["mask_dtype"]
                            )
                        )

                    def record(policy, y):

                        rows.append(
                            dict(
                                split=split,
                                block=block,
                                kind=kind,
                                value=val,
                                batch=batch_idx,
                                policy=policy,
                                fp32_finite=int(finite(fp)),
                                amp_finite=int(finite(amp)),
                                policy_finite=int(finite(y)),
                                nonfinite_logits=nbad(y),

                                rescued=int(
                                    finite(fp)
                                    and not finite(amp)
                                    and finite(y)
                                ),

                                introduced=int(
                                    finite(fp)
                                    and finite(amp)
                                    and not finite(y)
                                ),

                                logit_rmse_vs_fp32=rmse(y, fp)
                            )
                        )

                    record("FP32", fp)
                    record("AMP", amp)

                    for policy in POLICIES[2:]:

                        y, _ = e.run(
                            x, block, kind, val, policy
                        )

                        record(policy, y)
                        del y

                    del fp, amp

        # Save progress after each split.
        write_rows(
            out / (prefix + "_cases.csv"),
            rows
        )

        write_rows(
            out / (prefix + "_stages.csv"),
            stages
        )

    summary = []

    for split, _, _, _ in experiments:

        for policy in POLICIES:

            selected = [
                r for r in rows
                if r["split"] == split
                and r["policy"] == policy
                and r["fp32_finite"] == 1
            ]

            errs = [
                r["logit_rmse_vs_fp32"]
                for r in selected
                if math.isfinite(
                    r["logit_rmse_vs_fp32"]
                )
            ]

            result = dict(
                split=split,
                policy=policy,
                eligible_cases=len(selected),

                amp_failures=sum(
                    1 - r["amp_finite"]
                    for r in selected
                ),

                policy_failures=sum(
                    1 - r["policy_finite"]
                    for r in selected
                ),

                rescued=sum(
                    r["rescued"] for r in selected
                ),

                introduced=sum(
                    r["introduced"] for r in selected
                ),

                mean_finite_rmse=(
                    statistics.mean(errs)
                    if errs else float("nan")
                ),

                rmse_count=len(errs)
            )

            summary.append(result)
            print("SUMMARY", result, flush=True)

    write_rows(
        out / (prefix + "_summary.csv"),
        summary
    )


# ============================================================
# 10. GPU TIMING COMPARISON
# ============================================================

def run_timing(e, out, warmup, repeats):

    times = []

    ids = e.tok(
        Path(TEST).read_text(encoding="utf-8"),
        return_tensors="pt",
        add_special_tokens=False,
        verbose=False
    )["input_ids"][0]

    for bs, length in [
        (2, 128),
        (16, 512)
    ]:

        n = bs * length

        x = ids[
            EVAL_START:EVAL_START+n
        ].reshape(bs, length).cuda()

        for policy in POLICIES:

            # Only Block 2 receives attention-specific
            # protection during this timing benchmark.
            e.state.update(
                block=2,
                kind="normal",
                value=0.0,
                policy=policy,
                trace=False
            )

            def forward():

                with torch.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=(policy != "FP32")
                ):
                    return e.model(
                        x,
                        use_cache=False,
                        return_dict=True
                    ).logits

            with torch.inference_mode():

                for _ in range(warmup):
                    forward()

                torch.cuda.synchronize()

                samples = []

                for _ in range(repeats):

                    torch.cuda.synchronize()
                    start = time.perf_counter()

                    forward()

                    torch.cuda.synchronize()

                    samples.append(
                        1000 * (
                            time.perf_counter() - start
                        )
                    )

                torch.cuda.reset_peak_memory_stats()

                y = forward()
                torch.cuda.synchronize()

                times.append(
                    dict(
                        workload=f"{bs}x{length}",
                        policy=policy,
                        block_with_attention_protection=2,
                        median_ms=statistics.median(samples),
                        mean_ms=statistics.mean(samples),
                        peak_memory_mib=(
                            torch.cuda.max_memory_allocated()
                            / 1048576
                        ),
                        finite_logits=int(finite(y)),
                        warmup=warmup,
                        repeats=repeats
                    )
                )

                print(
                    "TIMING", times[-1],
                    flush=True
                )

                del y

        write_rows(
            out / "exp19_timing.csv",
            times
        )


# ============================================================
# 11. MAIN PROGRAM
# ============================================================

def main():

    a = argparse.ArgumentParser()

    a.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke"
    )

    a.add_argument(
        "--outdir",
        default="exp19_results"
    )

    a.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    a.add_argument(
        "--repeats",
        type=int,
        default=30
    )

    args = a.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True, parents=True)

    e = Experiment()

    try:

        e.replay_check(
            e.get_batches(
                TEST, EVAL_START, 1
            )[0]
        )

        run_cases(
            e, args.mode, out
        )

        if args.mode == "full":

            run_timing(
                e,
                out,
                args.warmup,
                args.repeats
            )

    finally:
        e.close()

    print(
        "EXP 19", args.mode.upper(),
        "COMPLETED", flush=True
    )


if __name__ == "__main__":
    main()
