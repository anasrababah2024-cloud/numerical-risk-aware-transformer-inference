# Final experiment reproduction package

This directory is the entry point for reproducing the main results of the operation-aware mixed-precision Transformer inference study. All experimental Python scripts, original SLURM scripts, text inputs and reference CSVs below are actual repository files.

## Experiments

- [Experiment 21](exp21_check.py): implements FP32 attention-score and softmax protection in all six blocks, attention output projection protection in blocks 1 and 6, MLP output projection protection in blocks 2, 3, 5 and 6; validates causal masking and replay equivalence, compares robustness, quality, latency and memory.
- [Experiment 22](exp22_unseen_validation.py): imports Experiment 21 and validates the frozen policy on nine perturbations, two sublayer types, six blocks and four batches (432 cases per policy), plus normal-text holdout quality. The proposed policy is EXTENDED_B1_B6.

## Environment

Historical logs record Tesla V100-PCIE-32GB, Python 3.10.5, torch 2.14.1+cu126, transformers 5.20.2, CUDA 12.6. See [environment](../docs/environment.md). requirements.txt records core versions only, not a verified complete lockfile. Use the original working environment when available. Install matching CUDA-enabled torch from the appropriate wheel index; availability of the recorded versions has not been independently tested.

## Run

From the repository root:

    cd reproduction
    # Activate your compatible GPU environment first.
    python prepare_model.py
    python -u exp21_check.py --mode smoke --outdir smoke21
    python -u exp22_unseen_validation.py --mode smoke --outdir smoke22
    python -u exp21_check.py --mode full --outdir exp21_results
    python -u exp22_unseen_validation.py --mode full --outdir exp22_results

The original WikiText validation and test files are included, so do not overwrite them. The original prepare_assets.py is retained for provenance: it assumes ~/research/project14 and only downloads the test split. Use prepare_model.py instead. Model weights are not committed because of size; the public model download is required and the exact historical checkpoint revision was not recorded.

For KU HPC, submit from this directory using sbatch --account=YOUR_AUTHORIZED_ACCOUNT run_reproduction.slurm (set VENV_PATH to your compatible environment). This is a new convenience script, not the historical submission. The four original SLURM scripts are preserved unchanged and assume ~/research/project14; adapt their working directory/account before running them from a different checkout.

## Reference outputs

[Reference CSVs](reference_results/) are unchanged historical results. Compare exp21_results and exp22_results against them; do not overwrite reference_results. The final 16x512 latency medians were 141.31 ms FP32, 60.01 ms AMP, 74.95 ms EXTENDED_B1_B6. Holdout results: 207 AMP failures, 4 protected failures, 203 rescues, zero introduced failures, 432 eligible stress cases. These are controlled perturbations, not natural text failure rates. Timing varies across runs.

## Provenance and limitations

Original successful full-run job IDs: 11862334 (Experiment 21) and 11867839 (Experiment 22). Their archived stdout and stderr are retained in [reference_logs/](reference_logs/). Experiment 21 source is marked restored; exact equivalence to the original execution has not been independently established. This package has not yet been rerun on a V100. The earlier development stages are summarized in the [main README](../README.md#research-development-and-experimental-flow), not distributed as separate runnable experiments.
