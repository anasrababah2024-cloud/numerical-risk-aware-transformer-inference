#!/bin/bash
#SBATCH --job-name=P14_Exp20_Full
#SBATCH --partition=gpu
#SBATCH --account=teach0030
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=exp20_full.%j.out
#SBATCH --error=exp20_full.%j.err

set -euo pipefail

module purge
module load gcc/9.4
module load libffi/3.4.2
module load python/3.10.5
module load cuda/12.6

cd "$HOME/research/project14"

source venv/bin/activate

python -u exp20_combined_precision.py \
    --mode full \
    --outdir exp20_results \
    --warmup 5 \
    --repeats 30
