#!/bin/bash
#SBATCH --job-name=gps-sparse-scale
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4
export TRITON_CACHE_DIR=/tmp/gpsnet-triton-${SLURM_JOB_ID}
genes=(130 960 3721)
exec .venv-rebuttal/bin/python -u scripts/rebuttal_complexity.py \
  --genes "${genes[$SLURM_ARRAY_TASK_ID]}" --repeats 15 --training-repeats 5 --warmups 10 \
  --output-root outputs/rebuttal/sparse_knn/complexity_with_transfer
