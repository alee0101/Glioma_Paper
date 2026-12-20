#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# Submits ImageNet-pretrained ResNet18 slice encoder + Transformer aggregation.

mkdir -p outputs/pretrained_slice_transformer

if [ ! -x .venv_logreg/bin/python ]; then
  echo "Missing .venv_logreg. Reuse the environment from the prior runs or create it first." >&2
  exit 1
fi

.venv_logreg/bin/python -m pip install -r requirements_pretrained_transformer.txt
sbatch pretrained_slice_transformer_job.sbatch
