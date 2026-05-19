#!/usr/bin/env bash
set -euo pipefail

export SPCONV_ALGO=native
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

torchrun --nproc_per_node=4 train_slat_fine.py \
  --data_root outputs/gelly_squeezed \
  --weights microsoft/TRELLIS-image-large \
  --save_dir checkpoints/slat-gelly-fine \
  --num_views 8 \
  --batch_size 2 \
  --accum_batches 8 \
  --precision bf16-mixed
