#!/bin/bash
#SBATCH --job-name=P14E21_Smoke
#SBATCH --partition=gpu
#SBATCH --account=teach0030
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=exp21_smoke.%j.out
#SBATCH --error=exp21_smoke.%j.err

set -euo pipefail

module purge
module load gcc/9.4
module load libffi/3.4.2
module load python/3.10.5
module load cuda/12.6

cd "$HOME/research/project14"

source venv/bin/activate

python -u exp21_check.py \
    --mode smoke \
    --outdir exp21_results
