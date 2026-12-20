#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# Submits a CPU Slurm job that reuses the existing logistic-regression venv
# and feature table.

mkdir -p outputs/random_forest_baseline

if [ ! -x .venv_logreg/bin/python ]; then
  echo "Missing .venv_logreg. Run the logistic regression setup first." >&2
  exit 1
fi

.venv_logreg/bin/python -m pip install -r requirements_logreg.txt
sbatch random_forest_job.sbatch
