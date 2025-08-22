#!/bin/bash

# Ensure the script stops if any command fails
set -e

# Function to run the experiment
run_experiment() {
    local gmf_activation_func=$1
    
    echo "Running experiment with gmf-activation: $gmf_activation_func"
    
    python GMFGNN_GCN.py \
        --gmf-activation "$gmf_activation_func"
}

# Dimensions to test
activation_funcs=('linear' 'relu' 'elu' 'prelu' 'selu' 'gelu' 'swish' 'mish' 'softplus' 'sigmoid' 'logsigmoid' 'bentidentity' 'tanh' 'softsign')

# Test each dimension
for activation_func in "${activation_funcs[@]}"; do
    run_experiment "$activation_func"
done

echo "All experiments completed!"