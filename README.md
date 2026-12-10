# Numerical-Risk-Aware Mixed-Precision Transformer Inference

**Offline Calibration and Operation-Aware Protection**

Research code and supporting results for the manuscript *Numerical-Risk-Aware Mixed-Precision Transformer Inference: Offline Calibration and Operation-Aware Protection*.

> **Repository status:** The historical KU HPC source archive is now available in [`hpc_project/`](hpc_project/). It contains 25 Python scripts, 29 SLURM scripts, 68 CSV results, and 70 output/error logs, along with supporting text and profiler artifacts. **Source transfer has been verified, but the experiments have not been rerun from this GitHub checkout.** The original model files and WikiText-2 token files are excluded from Git.

## Research question

Can FP16 numerical-range failures in transformer inference be addressed by protecting selected attention and multilayer-perceptron (MLP) operations in FP32, without incurring the full runtime cost of FP32 inference?

The study first characterizes overflow in attention QK products and output projections, as well as MLP output projections. It evaluates dynamic risk detection for an isolated MLP projection, then moves precision selection offline to avoid per-input detector and synchronization overhead.

## Frozen operation-aware precision policy

For the six transformer blocks of pretrained DistilGPT-2:

| Operation | FP32 protection | Remaining execution |
| --- | --- | --- |
| Attention QK scores and softmax | Blocks 1–6 | Other eligible attention operations follow AMP |
| Attention output projection `attn.c_proj` | Blocks 1 and 6 | Other blocks follow AMP |
| MLP output projection `mlp.c_proj` | Blocks 2, 3, 5, and 6 | Other blocks follow AMP |

The pretrained model weights remain stored in FP32. This policy changes selected arithmetic paths; it is **not weight quantization**. “AMP” refers to framework-managed autocast, not an assertion that every other operation executes in FP16.

## Headline observations

| Metric | Result |
| --- | --- |
| Holdout stress protocol | 432 controlled stress cases per policy |
| AMP non-finite final-logit cases | 207 / 432 |
| Frozen policy non-finite final-logit cases | 4 / 432 |
| AMP failures rescued | 203 / 207 (98.1%) |
| New failures introduced versus AMP | 0 in the tested cases |
| Median full-sequence latency, 16×512 | 74.95 ms (policy); 60.01 ms (AMP); 141.31 ms (FP32) |
| Speedup relative to FP32, 16×512 | 1.89× |
| Remaining holdout failures | Four MLP-directed cases at Block 4, offset −145 |

The 432 cases represent **nine perturbations × two sublayer types × six blocks × four shared text batches**; they are not 432 independent natural-language observations. Naturally occurring FP16 failures were not observed in the ordinary-text evaluation. The holdout used new text windows and perturbation families within the same corpus, model, and hardware.

## Repository guide

- [Original HPC archive](hpc_project/): original scripts, SLURM files, CSV outputs, and job logs with their source filenames preserved.
- [Experiment index](docs/experiment_index.md): scientific stages and paper/result crosswalk.
- [Reproduction guide](docs/reproduction_guide.md): KU HPC workflow and validation requirements.
- [Environment](docs/environment.md): recorded software and GPU environment.
- [Limitations and provenance](docs/known_limitations.md): methodological boundaries, original-code preservation, and data integrity.
- `experiments/`, `slurm/`, `results/`, `figures/`: organizational staging folders; the currently uploaded historical materials are kept together under `hpc_project/` to avoid breaking relative paths.
- `paper/`: manuscript and supplementary material when added.

## Reproducibility status

The original HPC project copy has been transferred. The final pipeline uses `hpc_project/exp21_check.py` and `hpc_project/exp22_unseen_validation.py` alongside results in `hpc_project/exp21_results/` and `hpc_project/exp22_results/`. The Experiment 21 source calls itself a **restored source**, so exact execution-equivalence to the historical job has not yet been established. To claim full reproducibility, run the archived scripts on the documented V100 environment and match their CSV outcomes to the paper. Some stored SLURM scripts retain the original KU account and environment configuration; adapt only as needed for your authorized cluster account.

## Sharing

This repository is currently private for academic review. The source, results, and manuscript may be released more broadly only after checking institutional and third-party redistribution requirements.

## Citation

A paper citation and release tag will be added once the manuscript metadata and repository contents are finalized.
