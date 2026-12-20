#!/bin/bash
#SBATCH --job-name=prexfo_interp
#SBATCH --output=outputs/interpretability/pretrained_slice_transformer/slurm-%j.out
#SBATCH --error=outputs/interpretability/pretrained_slice_transformer/slurm-%j.err
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/interpretability/pretrained_slice_transformer

.venv_logreg/bin/python -m pip install -r requirements_interpretability.txt
.venv_logreg/bin/python -u interpret_pretrained_transformer_ucsf.py
