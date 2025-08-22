#!/bin/bash

# Ensure the script stops if any command fails
set -e

# Function to run the experiment
run_experiment() {
    local edge_layers=("$@")

    echo "Running experiment with edge layers: ${edge_layers[@]}"

    python GNN_GCN.py \
        --edge-layers "${edge_layers[@]}"
}

# Neuron counts to test
neuron_counts=(8 16 32 64 128 256)

# Layer configurations to test
for neurons in "${neuron_counts[@]}"; do
    # Single layer
    # run_experiment "$neurons"
    
    # Two layers with same neurons
    run_experiment "$neurons" "$neurons"
    
    # Three layers with same neurons
    run_experiment "$neurons" "$neurons" "$neurons"
done

echo "All experiments completed!"