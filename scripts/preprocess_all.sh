#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

# Define the k value and workers
k=256
num_workers=32

# Base directory for inputs/outputs
base_dir="./kongzhuan"

# Ensure project root is on PYTHONPATH for src imports
export PYTHONPATH="$(pwd)"

# Define inputs: label|input_path|output_path|mode
datasets=(
    "NIH3T3_train|${base_dir}/NIH3T3_train.pkl|${base_dir}/NIH3T3_train|NIH3T3"
    "NIH3T3_test|${base_dir}/NIH3T3_test.pkl|${base_dir}/NIH3T3_test|NIH3T3"
    "U2OS_train|${base_dir}/U2OS_train.pkl|${base_dir}/U2OS_train|U2OS"
    "U2OS_test|${base_dir}/U2OS_test.pkl|${base_dir}/U2OS_test|U2OS"
    "Lung_train|${base_dir}/Lung_train.pkl|${base_dir}/Lung_train|Lung"
    "Lung_test|${base_dir}/Lung_test.pkl|${base_dir}/Lung_test|Lung"
)

# Loop over each dataset
for entry in "${datasets[@]}"; do
    IFS='|' read -r label input_path output_path mode <<< "$entry"
    echo "Processing dataset: $label"

    python ./src/data/df2parquet.py \
        "input_path=${input_path}" \
        "output_path=${output_path}" \
        "k=${k}" \
        "mode=${mode}" \
        "num_workers=${num_workers}"
done

echo "All datasets processed successfully."
