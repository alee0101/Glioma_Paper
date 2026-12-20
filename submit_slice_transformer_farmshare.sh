#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# Submits the CNN slice-embedding + Transformer aggregation model.

mkdir -p outputs/slice_transformer

if [ ! -x .venv_logreg/bin/python ]; then
  echo "Missing .venv_logreg. Reuse the environment from the prior runs or create it first." >&2
  exit 1
fi

.venv_logreg/bin/python -m pip install -r requirements_resnet.txt
sbatch slice_transformer_job.sbatch
