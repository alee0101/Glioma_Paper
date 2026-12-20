#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# Submits the tabular expert + slice Transformer expert Mixture-of-Experts model.

mkdir -p outputs/mixture_of_experts

if [ ! -x .venv_logreg/bin/python ]; then
  echo "Missing .venv_logreg. Reuse the environment from prior runs or create it first." >&2
  exit 1
fi

.venv_logreg/bin/python -m pip install -r requirements_resnet.txt
sbatch mixture_of_experts_job.sbatch
