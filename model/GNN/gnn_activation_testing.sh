#!/bin/bash

# Ensure the script stops if any command fails
set -e

# Function to run the experiment
run_experiment() {
    local gnn_activation_func=$1
    
    echo "Running experiment with gnn-activation: $gnn_activation_func"
    
    python GNN_GCN.py \
        --gnn-activation "$gnn_activation_func"
}

# Dimensions to test
activation_funcs=('linear' 'relu' 'elu' 'prelu' 'selu' 'gelu' 'swish' 'mish' 'softplus' 'sigmoid' 'logsigmoid' 'bentidentity' 'tanh' 'softsign')

# Test each dimension
for activation_func in "${activation_funcs[@]}"; do
    run_experiment "$activation_func"
done

echo "All experiments completed!"