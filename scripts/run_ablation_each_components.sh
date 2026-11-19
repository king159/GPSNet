# NIH3T3
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20258 ./src/train/train_main.py config=./configs/train/NIH3T3/ablation/encoder_avgpool.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20259 ./src/train/train_main.py config=./configs/train/NIH3T3/ablation/gene_query_crossattn.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/NIH3T3/ablation/vanilla_transformer.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/NIH3T3/gpsnet.yaml
# U2OS
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20258 ./src/train/train_main.py config=./configs/train/U2OS/ablation/encoder_avgpool.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20259 ./src/train/train_main.py config=./configs/train/U2OS/ablation/gene_query_crossattn.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/U2OS/ablation/vanilla_transformer.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/U2OS/gpsnet.yaml
# Lung
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20258 ./src/train/train_main.py config=./configs/train/Lung/ablation/encoder_avgpool.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20259 ./src/train/train_main.py config=./configs/train/Lung/ablation/gene_query_crossattn.yaml
# PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/Lung/ablation/vanilla_transformer.yaml
PYTHONPATH="${PWD}" CUDA_VISIBLE_DEVICES="1,3,4,5" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/train/train_main.py config=./configs/train/Lung/gpsnet.yaml
