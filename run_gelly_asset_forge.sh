#!/usr/bin/env bash
set -euo pipefail

export SPCONV_ALGO=native
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

DATA_ROOT="${DATA_ROOT:-/mnt/sda/hf/MVG/gelly}"
ASSET_ROOT="${ASSET_ROOT:-outputs/gelly_parallel}"
SQUEEZED_ROOT="${SQUEEZED_ROOT:-outputs/gelly_squeezed}"

python batch_infer_parallel.py \
  --data_root "${DATA_ROOT}" \
  --output_root "${ASSET_ROOT}" \
  --gpus 0,1,2,3 \
  --render_resolution 768 \
  --render_frames 120 \
  --texture_size 1024 \
  --multiimage_algo multidiffusion

python data_squeezer.py \
  --data_root "${DATA_ROOT}" \
  --asset_root "${ASSET_ROOT}" \
  --output_root "${SQUEEZED_ROOT}" \
  --image_size 518 \
  --max_points 40960

torchrun --nproc_per_node=4 train_ss_fine.py \
  --data_root "${SQUEEZED_ROOT}" \
  --weights microsoft/TRELLIS-image-large \
  --save_dir checkpoints/ss-gelly-fine \
  --num_views 8 \
  --batch_size 2 \
  --accum_batches 8 \
  --precision bf16-mixed

torchrun --nproc_per_node=4 train_slat_fine.py \
  --data_root "${SQUEEZED_ROOT}" \
  --weights microsoft/TRELLIS-image-large \
  --save_dir checkpoints/slat-gelly-fine \
  --num_views 8 \
  --batch_size 2 \
  --accum_batches 8 \
  --precision bf16-mixed
