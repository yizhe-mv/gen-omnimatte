#!/bin/bash
# batch run script for GPU job

# default
NUM_NODES=1
NODE_INDEX=0

# Use getopt to parse full-word options
OPTIONS=$(getopt -o "" --long nnodes:,node_index:,thread_per_node: -- "$@")
if [ $? -ne 0 ]; then
    echo "Invalid arguments provided."
    exit 1
fi

# Reorder the command-line arguments
eval set -- "$OPTIONS"

# Parse arguments
while true; do
    case "$1" in
        --nnodes) NUM_NODES="$2"; shift 2 ;;
        --node_index) NODE_INDEX="$2"; shift 2 ;;
        --) shift; break ;;  # End of options
        *) echo "Usage: $0 --nnodes <num> --node_index <num>" >&2; exit 1 ;;
    esac
done

echo "NUM_NODES: $NUM_NODES"
echo "NODE_INDEX: $NODE_INDEX"

GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Number of GPUs: $GPU_COUNT"
thread_per_gpu=1
THREAD_PER_NODE=$((GPU_COUNT * thread_per_gpu))
TOTAL_THREAD=$((NUM_NODES*THREAD_PER_NODE))

OFFSET=$((NODE_INDEX*THREAD_PER_NODE))
COMMAND=""
# Loop over each GPU
for (( i=0; i<$GPU_COUNT; i++ ))
do
    echo "Running command on GPU $i, thread $((OFFSET + i * thread_per_gpu))"
    COMMAND+="CUDA_VISIBLE_DEVICES=$i python3 inference/cogvideox_fun/predict_v2v.py --curr_thread=$((OFFSET + i * thread_per_gpu)) --total_thread $TOTAL_THREAD &"
done

# Remove the trailing '& ' and add 'wait' to ensure all background processes complete
COMMAND=${COMMAND%& }"wait"

# Execute the command string
eval $COMMAND
