#!/bin/bash
#SBATCH --job-name=P14_FinalPrecision
#SBATCH --partition=gpu
#SBATCH --account=teach0030
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=finalprecision.%j.out
#SBATCH --error=finalprecision.%j.err

set -e

module purge
module load gcc/9.4
module load libffi/3.4.2
module load python/3.10.5
module load cuda/12.6

cd "$HOME/research/project14"
source venv/bin/activate

python -u final_precision_validation.py
