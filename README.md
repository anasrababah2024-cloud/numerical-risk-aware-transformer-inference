# Numerical-Risk-Aware Mixed-Precision Transformer Inference

**Offline Calibration and Operation-Aware Protection**

Research code and supporting results for the manuscript *Numerical-Risk-Aware Mixed-Precision Transformer Inference: Offline Calibration and Operation-Aware Protection*.

> **Repository status:** Browse the [descriptively named experiment folders](experiments/README.md). The historical archive is available in [Google Drive](https://drive.google.com/drive/folders/1YswzYN52pijHeGuPtfxXf5xtqSTcDJWC). GitHub includes navigation and selected source/result copies; the archive has not been rerun from this checkout.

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

- **[Final reproduction package](reproduction/README.md):** start here to rerun Experiments 21 and 22 with original inputs and reference results.

- [Original HPC archive](https://drive.google.com/drive/folders/1YswzYN52pijHeGuPtfxXf5xtqSTcDJWC): original scripts, SLURM files, CSV outputs, and logs.
- [Experiment index](docs/experiment_index.md): scientific stages and paper/result crosswalk.
- [Reproduction guide](docs/reproduction_guide.md): KU HPC workflow and validation requirements.
- [Environment](docs/environment.md): recorded software and GPU environment.
- [Limitations and provenance](docs/known_limitations.md): methodological boundaries, original-code preservation, and data integrity.
- [Experiments](experiments/README.md): descriptive folders and direct artifact links.
- `paper/`: manuscript and supplementary material when added.

## Reproducibility status

The final pipeline uses the archived Experiment 21 and Experiment 22 scripts and results, accessible from the experiment index. The Experiment 21 source calls itself a **restored source**, so exact execution-equivalence to the historical job has not yet been established. To claim full reproducibility, run the archived scripts on the documented V100 environment and match their CSV outcomes to the paper. Some stored SLURM scripts retain the original KU account and environment configuration; adapt only as needed for your authorized cluster account.

## Sharing

This repository is currently private for academic review. The source, results, and manuscript may be released more broadly only after checking institutional and third-party redistribution requirements.

## Citation

A paper citation and release tag will be added once the manuscript metadata and repository contents are finalized.
