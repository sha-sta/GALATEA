#!/bin/bash

# Ensure the script stops if any command fails
set -e

# Function to run the experiment
run_experiment() {
    local layers=("$@")

    echo "Running experiment with layers: ${layers[@]}"

    python GNN_GCN.py \
        --gnn-layers "${layers[@]}"
}

# Neuron counts to test
neuron_counts=(64 128 256 512 1024)

# Layer configurations to test
for neurons in "${neuron_counts[@]}"; do
    # Single layer
    run_experiment "$neurons"
    
    # Two layers with same neurons
    run_experiment "$neurons" "$neurons"
    
    # Three layers with same neurons
    run_experiment "$neurons" "$neurons" "$neurons"
    
    # Four layers with same neurons
    run_experiment "$neurons" "$neurons" "$neurons" "$neurons"
    
    # Five layers with same neurons
    run_experiment "$neurons" "$neurons" "$neurons" "$neurons" "$neurons"
done

echo "All experiments completed!"