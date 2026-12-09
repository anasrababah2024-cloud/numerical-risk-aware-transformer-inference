# Environment and hardware

These are the *recorded* values from successful KU HPC GPU runs, not a fresh installation test.

| Component | Recorded environment |
| --- | --- |
| Accelerator | NVIDIA Tesla V100-PCIE-32GB |
| Python | 3.10.5 |
| PyTorch | 2.14.1+cu126 |
| Transformers | 5.20.2 |
| CUDA module | cuda/12.6 |
| GCC module | gcc/9.4 |
| libffi module | libffi/3.4.2 |
| Python module | python/3.10.5 |
| Model | pretrained DistilGPT-2, 6 transformer blocks, 768 hidden units, 3072 MLP units |
| Data | WikiText-2 raw text, local token windows |
| Precision | standard CUDA FP16 autocast with selected FP32 arithmetic; stored weights remain FP32 |

## KU HPC example

The published SLURM job scripts should include environment setup similar to:

```bash
module purge
module load gcc/9.4
module load libffi/3.4.2
module load python/3.10.5
module load cuda/12.6
source venv/bin/activate
```

Use the correct KU project account and partition only in the authorized HPC environment. Job submission specifics vary by cluster configuration. Do **not** upload the virtual environment, authentication credentials, or private data.

The login node may run a different default Python version. Always verify `python --version` and dependency imports in the intended module environment.
