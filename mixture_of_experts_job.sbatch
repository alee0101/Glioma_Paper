#!/bin/bash
#SBATCH --job-name=ucsf_moe
#SBATCH --output=outputs/mixture_of_experts/slurm-%j.out
#SBATCH --error=outputs/mixture_of_experts/slurm-%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/mixture_of_experts

.venv_logreg/bin/python -u train_mixture_of_experts_ucsf.py \
  --data-dir UCSF-PDGM-v5 \
  --label-csv UCSF-PDGM-metadata_v5.csv \
  --id-col ID \
  --grade-col "WHO CNS Grade" \
  --feature-csv outputs/logreg_baseline/features.csv \
  --out-dir outputs/mixture_of_experts \
  --slice-cache-dir outputs/slice_pooling_cnn/slice_cache \
  --modalities T1c_bias T2_bias FLAIR_bias ADC \
  --num-slices 32 \
  --image-size 160 \
  --batch-size 8 \
  --epochs 60 \
  --patience 15 \
  --num-workers 4 \
  --amp
