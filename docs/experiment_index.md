# Experiment index

This index organizes the project by **scientific question**, not simply by the chronological script number. Folder labels are navigation aids; preserve original source filenames and record the successful SLURM job ID beside each experiment.

| Stage / planned folder | Question addressed | Evidence to upload |
| --- | --- | --- |
| `01_baseline_fp32_amp` | How does ordinary FP32 compare with AMP? | baseline PyTorch scripts, FP32/AMP timing and numerical checks |
| `02_mlp_overflow_analysis` | Where do stressed MLP operations first become non-finite? | stage-level MLP diagnostics and original stress scripts |
| `03_runtime_risk_detectors` | Can dynamic magnitude bounds protect the isolated MLP projection economically? | global/channel/token-channel detector scripts, decisions, timing CSVs |
| `04_offline_mlp_calibration` | Which MLP projections are worth protecting offline? | one-at-a-time ranking, Top-2/Top-3/Top-4 refinements |
| `05_attention_mlp_stress` | Does attention have different failure modes from MLP? | sublayer stress cases, stage diagnostics |
| `06_attention_qk_replay` | Does FP16 QK multiplication overflow before softmax? | FP32 replay, score/softmax ablation CSVs |
| `07_combined_precision` | Do attention-score and MLP protection complement one another? | combined-policy scripts, cases, quality, timings |
| `08_attention_projection_protection` | Does protecting attention output projections in B1/B6 eliminate known residuals? | original `exp21_check.py`, SLURM scripts, results |
| `09_unseen_stress_validation` | Does the frozen policy work under new input windows and perturbation families? | original `exp22_unseen_validation.py`, SLURM scripts, 432-case CSVs |

## Figures and manuscript crosswalk

- Main Fig. 1: offline selection and fixed operation-aware execution.
- Main Fig. 2: QK-score, attention output projection, and MLP output projection overflow.
- Main Fig. 3: the evaluated online MLP risk detectors and measured overhead.
- Main Fig. 4: frozen-policy stress failure counts and full-model latency.
- Supplementary sections: detector details; initial MLP ranking; attention ablations; target-case corrections; holdout breakdown; scaling; reproducibility caveats.

## Integrity checklist for each experiment folder

1. Keep the **original tested** `.py` source filename.
2. Copy the matching `.slurm` or `.sh` submission file.
3. Record the successful **job ID**, date, and output files in a folder README.
4. Include concise CSVs and plot scripts; avoid huge transient logs.
5. Identify code that was edited **after** the recorded run.
6. State whether the results were used for policy selection, targeted correction, or holdout evaluation.

Never label an experiment as reproduced merely because a script looks similar to an earlier successful version.
