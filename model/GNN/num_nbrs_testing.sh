#!/bin/bash

# Ensure the script stops if any command fails
set -e

# Function to run the experiment
run_experiment() {
    local num_nbrs=$1
    
    echo "Running experiment with num_neighbors: $num_nbrs"
    
    python GNN_GCN.py \
        --num-neighbors "$num_nbrs"
}

# Dimensions to test
num_nbrs_list=(15 20 25 30 35 40 45 50 55 60)

# Test each dimension
for num_nbrs in "${num_nbrs_list[@]}"; do
    run_experiment "$num_nbrs"
done

echo "All experiments completed!"