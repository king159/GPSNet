#!/bin/bash

# Base command components
PYTHONPATH="/research/d7/gds/jhwang24/spatial/"
PYTHON_CMD="python -m torch.distributed.run --nproc_per_node=4 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=29500"
SCRIPT_PATH="/research/d7/gds/jhwang24/spatial/src/preprocess_data/main.py"
DATA_BASE_DIR="/research/d7/gds/jhwang24/data/kongzhuan"
CACHE_DIR="/research/d7/gds/jhwang24/spatial"

export HDF5_USE_FILE_LOCKING=FALSE

# Loop through slices and replicates
for slice in {1..3}; do
    for replicate in {1..3}; do
        echo "Processing Slice${slice}/Replicate${replicate}..."
        
        PYTHONPATH=$PYTHONPATH $PYTHON_CMD $SCRIPT_PATH \
            --data_base_dir="$DATA_BASE_DIR/Slice${slice}/Replicate${replicate}" \
            --cache_dir="$CACHE_DIR" \
            --output_dir="$DATA_BASE_DIR" \
            --log_file="process_s${slice}r${replicate}.log" \

        # Check if the command succeeded
        if [ $? -eq 0 ]; then
            echo "✅ Successfully completed Slice${slice}/Replicate${replicate}"
        else
            echo "❌ Failed processing Slice${slice}/Replicate${replicate}"
            exit 1
        fi
        echo "----------------------------------------"
    done
done

echo "🎉 All processing completed successfully!"