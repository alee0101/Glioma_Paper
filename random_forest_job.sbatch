#!/bin/bash
#SBATCH --job-name=ucsf_rf
#SBATCH --output=outputs/random_forest_baseline/slurm-%j.out
#SBATCH --error=outputs/random_forest_baseline/slurm-%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --partition=normal

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/random_forest_baseline

.venv_logreg/bin/python -u train_random_forest_ucsf.py \
  --data-dir UCSF-PDGM-v5 \
  --label-csv UCSF-PDGM-metadata_v5.csv \
  --id-col ID \
  --grade-col "WHO CNS Grade" \
  --out-dir outputs/random_forest_baseline \
  --feature-csv outputs/logreg_baseline/features.csv \
  --modalities T1c_bias T2_bias FLAIR_bias ADC \
  --threshold-metric balanced_accuracy
