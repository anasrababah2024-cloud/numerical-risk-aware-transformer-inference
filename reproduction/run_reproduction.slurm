#!/bin/bash
#SBATCH --job-name=P14_reproduction
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module purge
module load gcc/9.4 libffi/3.4.2 python/3.10.5 cuda/12.6
source "${VENV_PATH:-venv}/bin/activate"
python -u exp21_check.py --mode smoke --outdir smoke21
python -u exp22_unseen_validation.py --mode smoke --outdir smoke22
python -u exp21_check.py --mode full --outdir exp21_results
python -u exp22_unseen_validation.py --mode full --outdir exp22_results
