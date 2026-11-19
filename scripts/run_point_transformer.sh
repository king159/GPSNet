PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/1_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/NIH3T3/ablation/point_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/U2OS/ablation/point_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/Lung/ablation/point_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/1_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/NIH3T3/ablation/set_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/U2OS/ablation/set_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/Lung/ablation/set_transformer.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/1_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/NIH3T3/ablation/k256.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/U2OS/ablation/k256.yaml

PYTHONPATH="${PWD}" accelerate launch --config_file=./configs/accelerate/4_gpu.yaml --main_process_port=20251 ./src/evaluation/evaluate_main.py config=./configs/train/Lung/ablation/k256.yaml