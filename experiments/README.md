# Experiment navigation — supervisor review

[Original Google Drive archive](https://drive.google.com/drive/folders/1YswzYN52pijHeGuPtfxXf5xtqSTcDJWC). Source files and job logs remain in Drive; this index does not claim that the experiments have been rerun from GitHub. Early experiment numbering is a navigation reconstruction; confirm against original logs. GPU setup and profiling are grouped separately. Original file names are unchanged.

| ID | Topic | Linked items |
|---|---|---:|
| 00 | [GPU environment and CUDA profiling](00_gpu_environment_and_cuda_profiling/README.md) | 19 |
| 01 | [FP32 versus FP16 matrix multiplication](01_fp32_versus_fp16_matrix_multiplication/README.md) | 5 |
| 02 | [Floating point representation and rounding](02_floating_point_representation_and_rounding/README.md) | 5 |
| 03 | [Stable versus naive softmax](03_stable_versus_naive_softmax/README.md) | 5 |
| 04 | [Normalization numerical stability](04_normalization_numerical_stability/README.md) | 5 |
| 05 | [Transformer inference baseline](05_transformer_inference_baseline/README.md) | 5 |
| 06 | [Transformer layer precision analysis](06_transformer_layer_precision_analysis/README.md) | 5 |
| 07 | [Selective precision baseline](07_selective_precision_baseline/README.md) | 5 |
| 08 | [Adaptive precision prototype](08_adaptive_precision_prototype/README.md) | 5 |
| 09 | [Risk detector validation](09_risk_detector_validation/README.md) | 6 |
| 10 | [Injected stress precision evaluation](10_injected_stress_precision_evaluation/README.md) | 5 |
| 11 | [MLP stage diagnostics](11_mlp_stage_diagnostics/README.md) | 5 |
| 12 | [Projection risk detection](12_projection_risk_detection/README.md) | 6 |
| 13 | [Channel-aware risk detection](13_channel_aware_risk_detection/README.md) | 7 |
| 14 | [Offline MLP projection ranking](14_offline_mlp_projection_ranking/README.md) | 9 |
| 15 | [Workload scaling](15_workload_scaling/README.md) | 8 |
| 16 | [Precision budget and stage diagnostics](16_precision_budget_and_stage_diagnostics/README.md) | 10 |
| 17 | [Final MLP precision validation](17_final_mlp_precision_validation/README.md) | 10 |
| 18 | [Attention and MLP sensitivity](18_attention_and_mlp_sensitivity/README.md) | 7 |
| 19 | [Attention QK score overflow and FP32 replay](19_attention_qk_score_overflow_and_fp32_replay/README.md) | 17 |
| 20 | [Combined attention and MLP precision protection](20_combined_attention_and_mlp_precision_protection/README.md) | 13 |
| 21 | [Attention output projection protection](21_attention_output_projection_protection/README.md) | 14 |
| 22 | [Frozen policy holdout stress validation](22_frozen_policy_holdout_stress_validation/README.md) | 17 |

## Shared assets and uncategorized files

- [models](https://drive.google.com/drive/folders/19A12-nMwH-ESBW1JfEecAIyuWYB_uRLm)
- [wiki.valid.tokens](https://drive.google.com/file/d/1j0-mAL6fQUcsfOEPgvOSV-c1t46KylWk/view?usp=drivesdk)
- [wiki.test.tokens](https://drive.google.com/file/d/1_RCyHnnaS4aIf5s9k7ziVAGvY7UEzy6o/view?usp=drivesdk)
- [repo_inventory.txt](https://drive.google.com/file/d/1_-Fu5-ExcSeC6pkRM8LsJKnZ0pN3BtgR/view?usp=drivesdk)
- [prepare_assets.py](https://drive.google.com/file/d/1WmhYjazWm1wreE2w-nhpVfOQs9P5qPEw/view?usp=drivesdk)

See [environment](../docs/environment.md), [reproduction guide](../docs/reproduction_guide.md), and [limitations](../docs/known_limitations.md).
