#!/usr/bin/env bash
set -euo pipefail

# Run this from the repository root on a Slurm cluster (developed on Stanford FarmShare).
# It reuses the existing logistic-regression Python environment when available,
# installs ResNet dependencies, and submits
# the GPU Slurm job so training continues after you disconnect.

mkdir -p outputs/resnet_baseline

if [ -x .venv_logreg/bin/python ]; then
  PYTHON=.venv_logreg/bin/python
elif [ -x .venv_resnet/bin/python ]; then
  PYTHON=.venv_resnet/bin/python
else
  python3 -m venv .venv_resnet
  PYTHON=.venv_resnet/bin/python
fi

"${PYTHON}" -m pip install --upgrade pip
"${PYTHON}" -m pip install -r requirements_resnet.txt

sbatch resnet_job.sbatch
