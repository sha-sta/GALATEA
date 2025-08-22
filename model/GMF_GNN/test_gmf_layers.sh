#!/bin/bash

# Script to test different GMF layer configurations for GMFGNN_GCN model
# Created: April 1, 2025

echo "Starting GMF layer structure tests"
echo "===================================="

# Function to run a test with specific GMF layers
run_test() {
    local gmf_layers="$1"
    local config_name="$2"
    
    echo ""
    echo "Testing GMF layer configuration: $config_name"
    echo "Layer structure: $gmf_layers"
    echo "----------------------------------------"
    
    python GMFGNN_GCN.py \
        --gmf-layers $gmf_layers
    
    echo "Test completed for configuration: $config_name"
    echo "----------------------------------------"
}

# Create logs directory if it doesn't exist
mkdir -p logs

# Run tests for each GMF layer configuration
{
    # Configuration 1: 11 13 15
    run_test "11 13 15" "config_11_13_15"
    
    # Configuration 2: 9 11 13 15
    run_test "9 11 13 15" "config_9_11_13_15"
    
    # Configuration 3: 7 9 11 13 15
    run_test "7 9 11 13 15" "config_7_9_11_13_15"
    
    # Configuration 4: 5 7 9 11 13 15
    run_test "5 7 9 11 13 15" "config_5_7_9_11_13_15"
    
    # Configuration 5: 3 5 7 9 11 13 15
    run_test "3 5 7 9 11 13 15" "config_3_5_7_9_11_13_15"

    # Configuration 6: 9 12 15
    run_test "9 12 15" "config_9_12_15"
    
    # Configuration 7: 6 9 12 15
    run_test "6 9 12 15" "config_6_9_12_15"
    
    # Configuration 8: 3 6 9 12 15
    run_test "3 6 9 12 15" "config_3_6_9_12_15"
    
    # Configuration 9: 5 10 15
    run_test "5 10 15" "config_5_10_15"
    
    # Configuration 10: 3 9 15
    run_test "3 9 15" "config_3_9_15"

    echo ""
    echo "All GMF layer configuration tests completed!"
    echo "===================================="
} 2>&1 | tee logs/gmf_layer_tests_$(date +"%Y%m%d_%H%M%S").log

echo "Results have been saved to the logs directory"