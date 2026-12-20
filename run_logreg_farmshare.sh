#!/usr/bin/env bash
set -euo pipefail

# Run from the final229project directory on FarmShare.
# Uses UCSF-PDGM-metadata_v5.csv by default.

LABEL_CSV="${1:-UCSF-PDGM-metadata_v5.csv}"
OUT_DIR="${2:-outputs/logreg_baseline}"

python -m venv .venv_logreg
source .venv_logreg/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_logreg.txt

python train_logistic_regression_ucsf.py \
  --data-dir UCSF-PDGM-v5 \
  --label-csv "${LABEL_CSV}" \
  --id-col ID \
  --grade-col "WHO CNS Grade" \
  --out-dir "${OUT_DIR}" \
  --modalities T1c_bias T2_bias FLAIR_bias ADC \
  --threshold-metric balanced_accuracy
