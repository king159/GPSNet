#!/bin/bash
#SBATCH --job-name=gps-grouped-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-2%3
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export TRITON_CACHE_DIR=/tmp/gpsnet-grouped-eval-${SLURM_JOB_ID}
datasets=(NIH3T3 U2OS Lung)
exec .venv-rebuttal/bin/python -u scripts/rebuttal_grouped_cross_validate.py --dataset "${datasets[$SLURM_ARRAY_TASK_ID]}"
