#!/bin/bash
#SBATCH --job-name=rf_interp
#SBATCH --output=outputs/interpretability/random_forest/slurm-%j.out
#SBATCH --error=outputs/interpretability/random_forest/slurm-%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --partition=normal

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/interpretability/random_forest

.venv_logreg/bin/python -m pip install -r requirements_interpretability.txt
.venv_logreg/bin/python -u interpret_random_forest_ucsf.py
