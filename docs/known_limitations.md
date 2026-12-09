# Known limitations and evidence boundaries

1. **Synthetic activation stress.** Numeric failures were induced using controlled internal activation perturbations; ordinary WikiText-2 inference remained finite in recorded tests. Do not report stress failure fractions as real-world incidence.
2. **Same model, GPU, and corpus.** The holdout used new token positions and perturbation designs within the same dataset, model, and GPU—not external architecture or hardware validation.
3. **Selection versus evaluation.** Earlier calibration and targeted residual analysis informed the protected blocks. The 336-case zero-failure result was a targeted correction; the later 432-case holdout is the separate fixed-policy evaluation.
4. **Residual failure.** Four new holdout cases still failed under an unprotected MLP Block 4 negative offset of −145. The first failing internal Block 4 arithmetic stage was not fully instrumented.
5. **Runtime detector scope.** Detector comparisons were implemented for an isolated MLP projection in Python. The measured cost includes statistic computation, GPU–CPU extraction/synchronization, and dispatch. The result does not establish that all fused device-side detectors are slower.
6. **Stored parameters.** All pretrained weights remained FP32. Peak allocated CUDA memory savings do not imply compressed model weights.
7. **Performance scope.** Latency reflects synchronized full-sequence PyTorch forward passes without KV cache, not production token-by-token serving.
8. **Source provenance.** A local copy of the attention-protection script was accidentally overwritten during development and later reconstructed. Verify the final archived source against successful outputs and explicit replay/masking checks before claiming exact reproduction.
9. **Versioning.** Preserve earlier CSVs and scripts under their original names; label superseded code and never merge results from the two different 432-case stress protocols.
