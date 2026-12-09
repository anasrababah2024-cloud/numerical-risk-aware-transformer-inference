# Reproduction guide

This is a **staging guide**. The repository does not yet contain all tested scripts, results, and model/data instructions; do not assume it can reproduce the paper until the checklist below is complete.

## 1. Prepare the environment

On an authorized KU HPC GPU node, load the required software modules listed in [environment.md](environment.md). Set up an isolated virtual environment matching the versions recorded there. Do not copy an existing `venv/` directory into GitHub.

## 2. Obtain model and data

The original scripts expect a local pretrained DistilGPT-2 model directory and local WikiText-2 token files. They are **not** included in this initial repository. Document exact download instructions, provenance, licensing, and content checks before publishing a one-command reproduction workflow.

## 3. Run validation before the full benchmark

For each stage: perform `python -m py_compile`, inspect the actual source version, run the corresponding **smoke** SLURM job, verify it prints its completion marker without errors, and then submit the full run.

## 4. Confirm exact output provenance

For each reported result, identify the job ID, script revision, input token window, perturbation definition, precision policy, and CSV columns used by the figures. Regenerate figures from the CSVs instead of redrawing numerical values by hand.

## 5. Interpret outcomes correctly

- A failure case is **one stressed model forward pass** with any NaN/Inf in final logits.
- A non-finite tensor-element count is **not** a number of failed model-level cases.
- The holdout benchmark contains **432 controlled configurations per policy**, not 432 independent language samples.
- The frozen policy was established **before** the new holdout stress conditions were tested.
- Model weights were kept in FP32.
- Timing refers to PyTorch-level complete-sequence forwards with KV cache disabled, not production autoregressive generation.

## 6. Reproduction checklist (to complete)

- [ ] Upload exact successful Python sources.
- [ ] Upload matched SLURM scripts and record job IDs.
- [ ] Upload CSV outputs and a file-by-file provenance table.
- [ ] Verify matching model and dataset preparation.
- [ ] Upload reproducible plotting scripts and finalized figures.
- [ ] Smoke-run and full-run the archived source from a clean workspace.
- [ ] Tag a reviewed release after professor approval.
