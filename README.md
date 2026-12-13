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

## Supporting material

- [Historical experiment index](experiments/README.md): development sequence, with availability explicitly marked.
- [Environment](docs/environment.md) and [limitations](docs/known_limitations.md).

## Reproducibility status

The final package contains the actual scripts and reference inputs/results, not private archive links. Experiment 21 is marked restored in its source; exact equivalence to the historical execution has not been independently verified. The assembled package has not been rerun on a V100. The exact original model revision and complete dependency lockfile remain unverified. Earlier experiments are not all included.
