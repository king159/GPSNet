#!/usr/bin/env bash

# Run attention ablations (gene_aware, topk_similarity, radius, window)

# NIH3T3
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20301 ./src/train/train_main.py \
# config=./configs/train/NIH3T3/ablation/gene_aware.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20302 ./src/train/train_main.py \
# config=./configs/train/NIH3T3/ablation/topk_similarity.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20303 ./src/train/train_main.py \
# config=./configs/train/NIH3T3/ablation/radius.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20304 ./src/train/train_main.py \
# config=./configs/train/NIH3T3/ablation/window.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20304 ./src/train/train_main.py \
# config=./configs/train/NIH3T3/ablation/full.yaml
# # U2OS
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20305 ./src/train/train_main.py \
# config=./configs/train/U2OS/ablation/gene_aware.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20306 ./src/train/train_main.py \
# config=./configs/train/U2OS/ablation/topk_similarity.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20307 ./src/train/train_main.py \
# config=./configs/train/U2OS/ablation/radius.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
# accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20308 ./src/train/train_main.py \
# config=./configs/train/U2OS/ablation/window.yaml

# Lung
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20309 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/gene_aware.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20310 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/topk_similarity.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20311 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/radius.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20312 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/window.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" \
accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20312 ./src/train/train_main.py \
config=./configs/train/Lung/ablation/full.yaml
