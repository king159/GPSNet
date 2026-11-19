#!/bin/bash
#SBATCH --job-name=gps-human-base
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --array=0-53%18
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
exec .venv-rebuttal/bin/python -u scripts/rebuttal_human_baselines.py "${1:-train}" --index "${SLURM_ARRAY_TASK_ID}"
