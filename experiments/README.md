# Experiment archive

**To reproduce the main results, start with [the reproduction package](../reproduction/README.md), not this historical index.** Earlier entries document the development sequence; only files actually present in GitHub are marked available. Early numbering is reconstructed from the archive.

| Experiment | Purpose | Availability |
|---|---|---|
| [00 — gpu environment and cuda profiling](00_gpu_environment_and_cuda_profiling/README.md) | Verify GPU availability and CUDA profiling. | Historical description only |
| [01 — fp32 versus fp16 matrix multiplication](01_fp32_versus_fp16_matrix_multiplication/README.md) | Compare FP32 and FP16 matrix multiplication. | Historical description only |
| [02 — floating point representation and rounding](02_floating_point_representation_and_rounding/README.md) | Characterize floating-point rounding. | Historical description only |
| [03 — stable versus naive softmax](03_stable_versus_naive_softmax/README.md) | Compare stable and naive softmax. | Historical description only |
| [04 — normalization numerical stability](04_normalization_numerical_stability/README.md) | Assess normalization stability. | Historical description only |
| [05 — transformer inference baseline](05_transformer_inference_baseline/README.md) | Establish Transformer inference baseline. | Historical description only |
| [06 — transformer layer precision analysis](06_transformer_layer_precision_analysis/README.md) | Measure layer precision sensitivity. | Historical description only |
| [07 — selective precision baseline](07_selective_precision_baseline/README.md) | Evaluate selective precision. | Historical description only |
| [08 — adaptive precision prototype](08_adaptive_precision_prototype/README.md) | Prototype adaptive precision. | Historical description only |
| [09 — risk detector validation](09_risk_detector_validation/README.md) | Validate risk detection. | Historical description only |
| [10 — injected stress precision evaluation](10_injected_stress_precision_evaluation/README.md) | Evaluate injected numerical stress. | Historical description only |
| [11 — mlp stage diagnostics](11_mlp_stage_diagnostics/README.md) | Diagnose MLP stages. | Historical description only |
| [12 — projection risk detection](12_projection_risk_detection/README.md) | Investigate projection risk. | Historical description only |
| [13 — channel aware risk detection](13_channel_aware_risk_detection/README.md) | Compare channel-aware risk detectors. | Historical description only |
| [14 — offline mlp projection ranking](14_offline_mlp_projection_ranking/README.md) | Rank MLP projections offline. | Historical description only |
| [15 — workload scaling](15_workload_scaling/README.md) | Evaluate workload scaling. | Historical description only |
| [16 — precision budget and stage diagnostics](16_precision_budget_and_stage_diagnostics/README.md) | Refine the precision budget. | Historical description only |
| [17 — final mlp precision validation](17_final_mlp_precision_validation/README.md) | Validate MLP protection. | Historical description only |
| [18 — attention and mlp sensitivity](18_attention_and_mlp_sensitivity/README.md) | Compare attention and MLP sensitivity. | Historical description only |
| [19 — attention qk score overflow and fp32 replay](19_attention_qk_score_overflow_and_fp32_replay/README.md) | Diagnose QK overflow. | Historical description only |
| [20 — combined attention and mlp precision protection](20_combined_attention_and_mlp_precision_protection/README.md) | Combine attention and MLP protection. | Historical description only |
| [21 — attention output projection protection](21_attention_output_projection_protection/README.md) | Validate final projection protection and measure performance. | Files included |
| [22 — frozen policy holdout stress validation](22_frozen_policy_holdout_stress_validation/README.md) | Evaluate frozen policy on holdout stress and text. | Files included |
