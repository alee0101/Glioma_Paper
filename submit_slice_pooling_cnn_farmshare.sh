#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# Submits the 2D CNN with slice pooling as a GPU Slurm job.

mkdir -p outputs/slice_pooling_cnn

if [ ! -x .venv_logreg/bin/python ]; then
  echo "Missing .venv_logreg. Reuse the environment from the prior runs or create it first." >&2
  exit 1
fi

.venv_logreg/bin/python -m pip install -r requirements_resnet.txt
sbatch slice_pooling_cnn_job.sbatch
