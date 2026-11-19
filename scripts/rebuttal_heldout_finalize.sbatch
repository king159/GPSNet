#!/bin/bash
#SBATCH --job-name=gps-heldout-audit
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
.venv-rebuttal/bin/python -u scripts/rebuttal_heldout_prior.py
.venv-rebuttal/bin/python -u scripts/summarize_rebuttal_heldout.py
