#!/bin/bash
#SBATCH --job-name=ucsf_resnet_fix
#SBATCH --output=outputs/resnet_baseline/slurm-fixed-%j.out
#SBATCH --error=outputs/resnet_baseline/slurm-fixed-%j.err
#SBATCH --time=06:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/resnet_baseline

.venv_logreg/bin/python -u train_resnet_ucsf.py \
  --data-dir UCSF-PDGM-v5 \
  --label-csv UCSF-PDGM-metadata_v5.csv \
  --id-col ID \
  --grade-col "WHO CNS Grade" \
  --out-dir outputs/resnet_baseline \
  --cache-dir outputs/resnet_baseline/volume_cache \
  --modalities T1c_bias T2_bias FLAIR_bias ADC \
  --crop-size 96 96 96 \
  --batch-size 4 \
  --epochs 60 \
  --patience 15 \
  --num-workers 4 \
  --amp
