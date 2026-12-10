#!/bin/bash
#SBATCH --job-name=P14_GPU_Test
#SBATCH --partition=gpu
#SBATCH --account=teach0030
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=gpu_test.%j.out
#SBATCH --error=gpu_test.%j.err

set -e

module purge
module load gcc/9.4
module load libffi/3.4.2
module load python/3.10.5
module load cuda/12.6

cd "$HOME/research/project14"

source venv/bin/activate

echo "=== SLURM JOB INFORMATION ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

python -u gpu_test.py
