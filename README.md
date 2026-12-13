# Numerical-Risk-Aware Mixed-Precision Transformer Inference

Offline calibration and operation-aware protection for pretrained DistilGPT-2.

## Start here: reproduce the main results

**[Reproduction package and setup instructions](reproduction/README.md)**

The final implementation, evaluation code, original WikiText-2 inputs and reference CSVs are included locally. A compatible CUDA GPU environment is required; obtain the pretrained model using the supplied download script.

From a clone of this repository, with a compatible environment activated:

```bash
cd reproduction
python prepare_model.py
python -u exp21_check.py --mode smoke --outdir smoke21
python -u exp22_unseen_validation.py --mode smoke --outdir smoke22
python -u exp21_check.py --mode full --outdir exp21_results
python -u exp22_unseen_validation.py --mode full --outdir exp22_results
```

For KU HPC, after model preparation, submit from reproduction/:

```bash
sbatch --account=YOUR_AUTHORIZED_ACCOUNT run_reproduction.slurm
```

See [environment](docs/environment.md) for the recorded versions and [reproduction instructions](reproduction/README.md) for setup caveats.

## Main files

| File | Purpose |
|---|---|
| [exp21_check.py](reproduction/exp21_check.py) | Final precision policy, robustness, quality and timing |
| [exp22_unseen_validation.py](reproduction/exp22_unseen_validation.py) | Frozen-policy holdout validation (imports Exp21) |
| [run_reproduction.slurm](reproduction/run_reproduction.slurm) | Run smoke and full evaluations on KU HPC |
| [Reference results](reproduction/reference_results/) | Original CSVs for comparison |
| [Plotting helper](reproduction/figures/make_figures.py) | Generate two headline plots from CSVs |

## Proposed policy

FP32 QK scores, scaling, masking and softmax in all six blocks; FP32 attention output projection in blocks 1 and 6; FP32 MLP output projection in blocks 2, 3, 5 and 6. Other eligible operations follow AMP. Weights remain stored in FP32; this is not weight quantization.

## Reference results

| Metric | Archived result |
|---|---|
| Holdout stress cases per policy | 432 |
| AMP failures | 207 |
| Proposed policy failures | 4 |
| AMP failures rescued | 203/207 (98.1%) |
| Introduced failures | 0 |
| Median latency (16 × 512), FP32 / AMP / proposed | 141.31 / 60.01 / 74.95 ms |
| Speedup versus FP32 | 1.89× |

These are controlled perturbation results, not natural-text failure rates. Timing varies by hardware and run.

## Research development and experimental flow

The study progressed from GPU arithmetic benchmarks through numerical diagnostics, offline calibration and final evaluation. The table documents the historical sequence (00 is environment setup; early numbering is reconstructed). Experiments 01–20 informed development; their standalone scripts and outputs are not included in this focused release. The final two experiments contain the runnable implementation and evaluation code. Earlier experiments are not prerequisites for executing the frozen policy.

| ID | Experiment | Purpose | Released code |
|---|---|---|---|
| 00 | GPU setup and profiling | Verify CUDA execution and profiling on the V100. | Historical stage |
| 01 | FP32 vs FP16 GEMM | Measure latency, memory and numerical error. | Historical stage |
| 02 | Floating-point representation | Characterize rounding and reduced precision. | Historical stage |
| 03 | Softmax stability | Compare naive and stable softmax under large inputs. | Historical stage |
| 04 | Normalization stability | Investigate reduced-precision normalization. | Historical stage |
| 05 | Transformer baseline | Establish FP32 and AMP inference baselines. | Historical stage |
| 06 | Layer sensitivity | Investigate layer-dependent precision sensitivity. | Historical stage |
| 07 | Selective precision | Evaluate initial FP32 protection. | Historical stage |
| 08 | Adaptive precision | Prototype runtime precision selection. | Historical stage |
| 09 | Risk validation | Evaluate numerical risk detection. | Historical stage |
| 10 | Activation stress | Test controlled perturbations. | Historical stage |
| 11 | MLP diagnostics | Locate vulnerable intermediate MLP operations. | Historical stage |
| 12 | Projection risk | Investigate projection-level overflow prediction. | Historical stage |
| 13 | Channel-aware risk | Compare fine-grained detectors and runtime overhead. | Historical stage |
| 14 | Offline ranking | Rank vulnerable MLP output projections. | Historical stage |
| 15 | Workload scaling | Evaluate batch-size and sequence-length effects. | Historical stage |
| 16 | Precision budget | Refine protected operations with stage diagnostics. | Historical stage |
| 17 | MLP validation | Validate the selected MLP protection policy. | Historical stage |
| 18 | Attention and MLP sensitivity | Compare failure mechanisms in the two sublayers. | Historical stage |
| 19 | Attention QK overflow | Test FP32 score computation before scaling and softmax. | Historical stage |
| 20 | Combined protection | Combine attention-score and MLP protection. | Historical stage |
| 21 | Final operation-aware policy | Validate causal masking, protect attention output projections, and measure robustness, quality and latency. | [exp21_check.py](reproduction/exp21_check.py) |
| 22 | Frozen-policy holdout | Evaluate new perturbation families and text windows without changing the policy. | [exp22_unseen_validation.py](reproduction/exp22_unseen_validation.py) |

## Repository contents

- [reproduction/](reproduction/README.md): final code, model preparation, SLURM jobs, input data, CSVs and plotting helper.
- [docs/](docs/environment.md): recorded environment and methodological limitations.

## Reproducibility status

The final package contains the actual scripts and reference inputs/results, not private archive links. Experiment 21 is marked restored in its source; exact equivalence to the historical execution has not been independently verified. The assembled package has not been rerun on a V100. The exact original model revision and complete dependency lockfile remain unverified. Earlier experiments are not all included.
