#!/bin/bash

# Set environment variables
export PYTHONPATH="./"
export HDF5_USE_FILE_LOCKING="FALSE"
# export WANDB_MODE="offline"


accelerate launch \
    --config_file="./configs/accelerate/multi_gpu.yaml" \
    --main_process_port=20258 \
    "./src/train/train_main.py" \
    config="./configs/train/training_demo.yaml"
