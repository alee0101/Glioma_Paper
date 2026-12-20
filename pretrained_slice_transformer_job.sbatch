#!/bin/bash
#SBATCH --job-name=ucsf_prexfo
#SBATCH --output=outputs/pretrained_slice_transformer/slurm-%j.out
#SBATCH --error=outputs/pretrained_slice_transformer/slurm-%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p outputs/pretrained_slice_transformer
mkdir -p outputs/pretrained_slice_transformer/torch_cache

export TORCH_HOME="${SLURM_SUBMIT_DIR:-$(pwd)}"/outputs/pretrained_slice_transformer/torch_cache
export XDG_CACHE_HOME="${SLURM_SUBMIT_DIR:-$(pwd)}"/outputs/pretrained_slice_transformer/torch_cache

.venv_logreg/bin/python -u train_pretrained_slice_transformer_ucsf.py \
  --data-dir UCSF-PDGM-v5 \
  --label-csv UCSF-PDGM-metadata_v5.csv \
  --id-col ID \
  --grade-col "WHO CNS Grade" \
  --out-dir outputs/pretrained_slice_transformer \
  --cache-dir outputs/slice_pooling_cnn/slice_cache \
  --modalities T1c_bias T2_bias FLAIR_bias ADC \
  --num-slices 32 \
  --image-size 160 \
  --batch-size 8 \
  --epochs 60 \
  --patience 15 \
  --num-workers 4 \
  --embed-dim 256 \
  --transformer-layers 2 \
  --transformer-heads 4 \
  --freeze-encoder-epochs 5 \
  --amp
