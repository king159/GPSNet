#!/usr/bin/env bash

# Run kNN ablations (k1, k16, k1024, k2048)

# NIH3T3
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="2,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20301 ./src/train/train_main.py \
config=./configs/train/NIH3T3/ablation/k1.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20302 ./src/train/train_main.py \
config=./configs/train/NIH3T3/ablation/k16.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20303 ./src/train/train_main.py \
config=./configs/train/NIH3T3/ablation/k1024.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20304 ./src/train/train_main.py \
config=./configs/train/NIH3T3/ablation/k2048.yaml
# U2OS
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20305 ./src/train/train_main.py \
config=./configs/train/U2OS/ablation/k1.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20306 ./src/train/train_main.py \
config=./configs/train/U2OS/ablation/k16.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20307 ./src/train/train_main.py \
config=./configs/train/U2OS/ablation/k1024.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20308 ./src/train/train_main.py \
config=./configs/train/U2OS/ablation/k2048.yaml
# Lung
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20309 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/k1.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20310 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/k16.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20311 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/k1024.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20312 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/k2048.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20312 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/full.yaml
