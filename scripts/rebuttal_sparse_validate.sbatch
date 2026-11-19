#!/bin/bash
#SBATCH --job-name=gps-sparse-id
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-8%9
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
export TRITON_CACHE_DIR=/tmp/gpsnet-triton-${SLURM_JOB_ID}
datasets=(NIH3T3 U2OS Lung)
seeds=(42 137 2026)
dataset=${datasets[$((SLURM_ARRAY_TASK_ID / 3))]}
seed=${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}
exec .venv-rebuttal/bin/python -u scripts/rebuttal_sparse_validate.py --dataset "$dataset" --seed "$seed"
