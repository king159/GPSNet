#!/bin/bash
#SBATCH --job-name=gps-heldout
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-8%9
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
variants=(gpsnet shuffle pointfish)
seeds=(42 137 2026)
variant=${variants[$((SLURM_ARRAY_TASK_ID % 3))]}
seed=${seeds[$((SLURM_ARRAY_TASK_ID / 3))]}
exec .venv-rebuttal/bin/python -u -m src.rebuttal.heldout_runner --variant "$variant" --seed "$seed" --workers 2 --no-recovery-checkpoint
