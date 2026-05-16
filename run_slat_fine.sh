torchrun --nproc_per_node=4 train_slat_fine.py \
    --data_root /mnt/sda/hf/MVG/gelly/fine_tune_dataset \
    --weights microsoft/TRELLIS-image-large \
    --save_dir checkpoints/slat-fine-tuned \
    --batch_size 2 \
    --lr 5e-5
