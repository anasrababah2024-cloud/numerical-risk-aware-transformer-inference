#!/usr/bin/env python3
"""
EXPERIMENT 22
Final holdout validation of the frozen precision policy.

Requires:
    exp21_check.py
    wiki.test.tokens
    models/distilgpt2/

Run:
    python -u exp22_unseen_validation.py --mode smoke
    python -u exp22_unseen_validation.py --mode full
"""

import argparse
import csv
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

# Reuse the validated attention implementation from Exp 21.
from exp21_check import Bench, good, bad, rms


# ============================================================
# 1. FROZEN EXPERIMENT CONFIGURATION
# ============================================================

TEST_FILE = "wiki.test.tokens"

# Different token windows from those used in Exp 18–21.
STRESS_START = 160000
QUALITY_START = 180000

# These protection decisions are FIXED.
MLP_PROTECTED_BLOCKS = {2, 3, 5, 6}
ATTENTION_PROTECTED_PROJECTIONS = {1, 6}

POLICIES = [
    "FP32",
    "AMP",
    "MLP_TOP4",
    "COMBINED",
    "EXTENDED_B1_B6",
    "EXTENDED_ALL_PROJ",
    "COMBINED_FULL_ATT",
]

# Nine new perturbations not used in the earlier benchmark.
STRESSES = [
    ("negative_offset", 45.0),
    ("negative_offset", 95.0),
    ("negative_offset", 145.0),
    ("multiply", 8.0),
    ("multiply", 24.0),
    ("multiply", -8.0),
    ("alternate_channels", 60.0),
    ("alternate_channels", 120.0),
    ("sparse_channels", 170.0),
]


# ============================================================
# 2. SAVE RESULTS TO CSV
# ============================================================

def save_csv(filename, rows):

    if not rows:
        print(
            "No rows for", filename,
            flush=True
        )
        return

    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        "SAVED:", filename,
        "ROWS:", len(rows),
        flush=True
    )


# ============================================================
# 3. NEW PERTURBATION INJECTION
# ============================================================

class UnseenStress:
    """
    Install additional forward pre-hooks on attention and MLP.

    The original Experiment 21 stress hooks are disabled
    by calling Bench.run(..., kind="normal").

    Only one new stress is active in each forward pass.
    """

    def __init__(self, bench):

        self.bench = bench
        self.active = None
        self.hits = 0
        self.handles = []

        for block_id, block in enumerate(
            bench.model.transformer.h,
            start=1
        ):

            for location, module in [
                ("attention", block.attn),
                ("mlp", block.mlp)
            ]:

                hook = self.make_hook(
                    block_id,
                    location
                )

                handle = module.register_forward_pre_hook(
                    hook
                )

                self.handles.append(handle)

    def make_hook(self, block_id, location):

        def hook(module, args):

            if self.active is None:
                return None

            target, target_loc, name, value = self.active

            if (
                target != block_id
                or target_loc != location
            ):
                return None

            x = args[0].float()
            feature_count = x.shape[-1]

            # --------------------------------------------
            # Negative additive offset
            # --------------------------------------------

            if name == "negative_offset":

                modified = x - value

            # --------------------------------------------
            # Multiply every activation
            # --------------------------------------------

            elif name == "multiply":

                modified = x * value

            # --------------------------------------------
            # Alternate positive/negative channel shifts
            # --------------------------------------------

            elif name == "alternate_channels":

                channel_ids = torch.arange(
                    feature_count,
                    device=x.device
                )

                signs = (
                    (channel_ids % 2) * 2 - 1
                ).to(x.dtype)

                signs = signs.view(
                    1, 1, feature_count
                )

                modified = x + value * signs

            # --------------------------------------------
            # Add outliers to every 16th channel
            # --------------------------------------------

            elif name == "sparse_channels":

                channel_ids = torch.arange(
                    feature_count,
                    device=x.device
                )

                selector = (
                    channel_ids % 16 == 0
                ).to(x.dtype)

                selector = selector.view(
                    1, 1, feature_count
                )

                modified = x + value * selector

            else:

                raise ValueError(
                    "Unknown stress: " + name
                )

            self.hits += 1

            return (
                modified,
            ) + tuple(args[1:])

        return hook

    def arm(
        self,
        block,
        location,
        name,
        value
    ):

        self.active = (
            block,
            location,
            name,
            value
        )

    def disarm(self):
        self.active = None

    def close(self):

        for handle in self.handles:
            handle.remove()


# ============================================================
# 4. EXECUTE ONE POLICY WITH THE SAME INPUT STRESS
# ============================================================

def run_policy(
    bench,
    injector,
    tokens,
    block,
    location,
    stress_name,
    stress_value,
    policy,
    trace=False
):

    injector.hits = 0

    if stress_name == "normal":
        injector.disarm()

    else:
        injector.arm(
            block,
            location,
            stress_name,
            stress_value
        )

    try:

        # IMPORTANT:
        # Set kind="normal" to disable the old Exp21
        # stress hook while preserving precision policies.

        logits, diagnostics = bench.run(
            tokens,
            policy,
            target=block,
            location=location,
            kind="normal",
            amount=0.0,
            trace=trace
        )

    finally:
        injector.disarm()

    expected_hits = (
        0 if stress_name == "normal"
        else 1
    )

    if injector.hits != expected_hits:

        raise RuntimeError(
            "Incorrect stress hook execution: "
            f"{injector.hits}; expected {expected_hits}"
        )

    return logits, diagnostics


# ============================================================
# 5. ROBUSTNESS TEST
# ============================================================

def robustness(
    bench,
    injector,
    mode,
    output_dir
):

    if mode == "smoke":

        blocks = [1, 6]

        selected_stresses = [
            STRESSES[0],
            STRESSES[6],
            STRESSES[8],
        ]

        batch_count = 1

    else:

        blocks = range(1, 7)

        selected_stresses = STRESSES

        batch_count = 4

    batches = bench.batches(
        TEST_FILE,
        STRESS_START,
        batch_count,
        batch=2,
        length=128
    )

    all_results = []
    residual_diagnostics = []

    for location in [
        "attention",
        "mlp"
    ]:

        for block in blocks:

            print(
                "TESTING:",
                location,
                "BLOCK:", block,
                flush=True
            )

            for stress_name, stress_value in selected_stresses:

                for batch_index, tokens in enumerate(
                    batches
                ):

                    # ------------------------------------
                    # Full FP32 reference
                    # ------------------------------------

                    fp32_logits, _ = run_policy(
                        bench,
                        injector,
                        tokens,
                        block,
                        location,
                        stress_name,
                        stress_value,
                        "FP32"
                    )

                    # ------------------------------------
                    # Original AMP baseline
                    # ------------------------------------

                    amp_logits, _ = run_policy(
                        bench,
                        injector,
                        tokens,
                        block,
                        location,
                        stress_name,
                        stress_value,
                        "AMP"
                    )

                    fp32_finite = good(fp32_logits)
                    amp_finite = good(amp_logits)

                    # ------------------------------------
                    # Compare every precision policy
                    # ------------------------------------

                    for policy in POLICIES:

                        if policy == "FP32":

                            output = fp32_logits
                            diagnostics = {}

                        elif policy == "AMP":

                            output = amp_logits
                            diagnostics = {}

                        else:

                            output, diagnostics = run_policy(
                                bench,
                                injector,
                                tokens,
                                block,
                                location,
                                stress_name,
                                stress_value,
                                policy,
                                trace=(
                                    policy == "EXTENDED_B1_B6"
                                    and location == "attention"
                                )
                            )

                        policy_finite = good(output)

                        rescued = (
                            fp32_finite
                            and not amp_finite
                            and policy_finite
                        )

                        introduced = (
                            fp32_finite
                            and amp_finite
                            and not policy_finite
                        )

                        all_results.append({
                            "location": location,
                            "block": block,
                            "stress": stress_name,
                            "value": stress_value,
                            "batch": batch_index,
                            "policy": policy,
                            "fp32_finite": int(fp32_finite),
                            "amp_finite": int(amp_finite),
                            "policy_finite": int(policy_finite),
                            "nonfinite_logits": bad(output),
                            "rescued": int(rescued),
                            "introduced": int(introduced),
                            "rmse_vs_fp32": rms(
                                output,
                                fp32_logits
                            ),
                        })

                        # Record intermediate values for
                        # cases the extended policy cannot rescue.

                        if diagnostics and not policy_finite:

                            record = {
                                "location": location,
                                "block": block,
                                "stress": stress_name,
                                "value": stress_value,
                                "batch": batch_index,
                                "policy": policy,
                            }

                            for stage, measurement in (
                                diagnostics.items()
                            ):

                                record[
                                    stage + "_nonfinite"
                                ] = measurement["nonfinite"]

                                record[
                                    stage + "_max_finite"
                                ] = measurement["max_finite_abs"]

                            residual_diagnostics.append(
                                record
                            )

                        if policy not in (
                            "FP32",
                            "AMP"
                        ):
                            del output

                    del fp32_logits, amp_logits

        # Save results as each sublayer finishes.
        save_csv(
            output_dir / "exp22_cases.csv",
            all_results
        )

        save_csv(
            output_dir / "exp22_residual_diagnostics.csv",
            residual_diagnostics
        )

    # ========================================================
    # 6. SUMMARIZE FAILURES
    # ========================================================

    summary = []

    for location_group in [
        "attention",
        "mlp",
        "both"
    ]:

        for policy in POLICIES:

            group = [
                row for row in all_results
                if (
                    row["policy"] == policy
                    and (
                        location_group == "both"
                        or row["location"] == location_group
                    )
                )
            ]

            # Cases with non-finite FP32 references
            # cannot demonstrate FP16-specific failures.

            eligible = [
                row for row in group
                if row["fp32_finite"] == 1
            ]

            finite_errors = [
                row["rmse_vs_fp32"]
                for row in eligible
                if math.isfinite(
                    row["rmse_vs_fp32"]
                )
            ]

            record = {
                "location": location_group,
                "policy": policy,
                "total_cases": len(group),
                "fp32_nonfinite_cases": (
                    len(group) - len(eligible)
                ),
                "eligible_cases": len(eligible),

                "amp_failures": sum(
                    1 - r["amp_finite"]
                    for r in eligible
                ),

                "policy_failures": sum(
                    1 - r["policy_finite"]
                    for r in eligible
                ),

                "rescued": sum(
                    r["rescued"]
                    for r in eligible
                ),

                "introduced": sum(
                    r["introduced"]
                    for r in eligible
                ),

                "mean_finite_rmse": (
                    statistics.mean(finite_errors)
                    if finite_errors
                    else float("nan")
                ),

                "finite_rmse_cases": len(
                    finite_errors
                ),
            }

            summary.append(record)

            print(
                "SUMMARY:", record,
                flush=True
            )

    save_csv(
        output_dir / "exp22_summary.csv",
        summary
    )


# ============================================================
# 7. NORMAL-TEXT HOLDOUT QUALITY
# ============================================================

def holdout_quality(
    bench,
    injector,
    output_dir
):

    injector.disarm()

    # 128 sequences x 128 tokens.
    # Each sequence contributes 127 predictions.
    # Total = 16,256 next-token targets.

    batches = bench.batches(
        TEST_FILE,
        QUALITY_START,
        16,
        batch=8,
        length=128
    )

    totals = {
        policy: {
            "loss": 0.0,
            "tokens": 0,
            "squared_error": 0.0,
            "elements": 0,
            "correct": 0,
            "predictions": 0,
            "bad_batches": 0,
        }
        for policy in POLICIES
    }

    for batch_index, tokens in enumerate(
        batches
    ):

        reference, _ = run_policy(
            bench,
            injector,
            tokens,
            2,
            "attention",
            "normal",
            0.0,
            "FP32"
        )

        targets = tokens[:, 1:].contiguous()

        for policy in POLICIES:

            if policy == "FP32":

                logits = reference

            else:

                logits, _ = run_policy(
                    bench,
                    injector,
                    tokens,
                    2,
                    "attention",
                    "normal",
                    0.0,
                    policy
                )

            stats = totals[policy]

            if not good(logits):

                stats["bad_batches"] += 1

                continue

            predicted_logits = (
                logits[:, :-1, :].float()
            )

            # Cross-entropy for perplexity.
            stats["loss"] += F.cross_entropy(
                predicted_logits.reshape(
                    -1,
                    predicted_logits.shape[-1]
                ),
                targets.reshape(-1),
                reduction="sum"
            ).item()

            stats["tokens"] += (
                targets.numel()
            )

            # Error relative to FP32 logits.
            stats["squared_error"] += (
                logits.float() - reference.float()
            ).square().sum().item()

            stats["elements"] += (
                logits.numel()
            )

            # Top-1 prediction agreement.
            stats["correct"] += (
                predicted_logits.argmax(-1)
                == reference[:, :-1, :].argmax(-1)
            ).sum().item()

            stats["predictions"] += (
                targets.numel()
            )

            if policy != "FP32":
                del logits

        print(
            "QUALITY BATCH:",
            batch_index + 1,
            "/",
            len(batches),
            flush=True
        )

    quality_results = []

    for policy, values in totals.items():

        n = values["tokens"]

        result = {
            "policy": policy,
            "next_token_targets": n,
            "nonfinite_batches": values["bad_batches"],

            "perplexity": (
                math.exp(
                    values["loss"] / n
                )
                if n
                else float("nan")
            ),

            "logit_rmse": (
                math.sqrt(
                    values["squared_error"]
                    / values["elements"]
                )
                if values["elements"]
                else float("nan")
            ),

            "top1_agreement": (
                values["correct"]
                / values["predictions"]
                if values["predictions"]
                else float("nan")
            ),
        }

        quality_results.append(result)

        print(
            "QUALITY SUMMARY:",
            result,
            flush=True
        )

    save_csv(
        output_dir / "exp22_holdout_quality.csv",
        quality_results
    )


# ============================================================
# 8. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "smoke",
            "full"
        ],
        default="smoke"
    )

    parser.add_argument(
        "--outdir",
        default="exp22_results"
    )

    args = parser.parse_args()

    output_dir = Path(args.outdir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "EXPERIMENT 22: UNSEEN STRESS VALIDATION",
        flush=True
    )

    print(
        "New perturbations:",
        STRESSES,
        flush=True
    )

    print(
        "Frozen MLP blocks:",
        sorted(MLP_PROTECTED_BLOCKS),
        flush=True
    )

    print(
        "Frozen attention output blocks:",
        sorted(ATTENTION_PROTECTED_PROJECTIONS),
        flush=True
    )

    print(
        "Token windows:",
        STRESS_START,
        QUALITY_START,
        flush=True
    )

    bench = Bench()

    injector = UnseenStress(bench)

    try:

        # Repeat Exp21 numerical equivalence and masking
        # checks on the new input window.
        bench.validate(
            bench.batches(
                TEST_FILE,
                STRESS_START,
                1
            )[0]
        )

        robustness(
            bench,
            injector,
            args.mode,
            output_dir
        )

        if args.mode == "full":

            holdout_quality(
                bench,
                injector,
                output_dir
            )

    finally:

        injector.close()
        bench.close()

    print(
        "EXPERIMENT 22",
        args.mode.upper(),
        "COMPLETED",
        flush=True
    )


if __name__ == "__main__":
    main()
