import pickle
import time
import cProfile
import pstats
import joblib
import argparse
import os

import torch
import torch_geometric
import torch.nn as nn
import torch.nn.functional as F
from torcheval.metrics.functional import r2_score
from torch.amp import GradScaler, autocast
from torch.optim import AdamW, lr_scheduler
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GCNConv
from torch_geometric.nn.norm import GraphNorm
import numpy as np
from scipy import stats
import random

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_activation_function(activation_name):
    """
    Helper function to return both Module and functional activation functions.
    
    Args:
        activation_name (str): Name of the activation function.
    
    Returns:
        tuple: (functional_activation, module_activation)
    """
    # Custom bent identity function implementations
    def bent_identity(x):
        return ((torch.sqrt(x**2 + 1) - 1) / 2) + x
    
    class BentIdentity(nn.Module):
        def forward(self, x):
            return ((torch.sqrt(x**2 + 1) - 1) / 2) + x
    
    activations = {
        'linear': (lambda x: x, nn.Identity()),  # Simple identity function for functional version
        'relu': (F.relu, nn.ReLU()),
        'elu': (F.elu, nn.ELU()),
        'prelu': (F.prelu, nn.PReLU()),
        'selu': (F.selu, nn.SELU()),
        'gelu': (F.gelu, nn.GELU()),
        'swish': (F.silu, nn.SiLU()),
        'mish': (F.mish, nn.Mish()),
        'softplus': (F.softplus, nn.Softplus()),
        'sigmoid': (F.sigmoid, nn.Sigmoid()),
        'logsigmoid': (F.logsigmoid, nn.LogSigmoid()),
        'bentidentity': (bent_identity, BentIdentity()),
        'tanh': (F.tanh, nn.Tanh()),
        'softsign': (F.softsign, nn.Softsign()),
    }
    return activations.get(activation_name, (F.relu, nn.ReLU()))  # Default to ReLU


class EdgeWeightNetwork(nn.Module):
    def __init__(
        self, 
        edge_dim, 
        hidden_dims=[16],
        activation=(F.relu, nn.ReLU()),
        final_activation=(torch.sigmoid, nn.Sigmoid())
    ):
        super(EdgeWeightNetwork, self).__init__()
        
        # Check if using PReLU activation
        self.is_prelu = (activation[0] == F.prelu)
        
        # Create dynamic MLP layers
        self.layers = nn.ModuleList()
        if self.is_prelu:
            self.prelu_layers = nn.ModuleList()
        
        # Input layer
        prev_dim = edge_dim
        
        # Add hidden layers
        for h_dim in hidden_dims:
            self.layers.append(nn.Linear(prev_dim, h_dim))
            if self.is_prelu:
                self.prelu_layers.append(nn.PReLU(num_parameters=h_dim))
            prev_dim = h_dim
        
        # Output layer
        self.output_layer = nn.Linear(prev_dim, 1)
        self.final_activation = final_activation[1]  # Use module-based final activation
        
        # Store functional activation for non-PReLU case
        if not self.is_prelu:
            self.activation = activation[1]
    
    def forward(self, edge_attr):
        x = edge_attr
        
        # Apply hidden layers with appropriate activation
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.is_prelu:
                x = self.prelu_layers[i](x)
            else:
                x = self.activation(x)
        
        # Apply output layer with final activation
        x = self.output_layer(x)
        x = self.final_activation(x)
        
        return x.squeeze(-1)


class GMF_GCN(torch.nn.Module):
    def __init__(
        self,
        num_features,
        gmf_hidden_dims=[64, 32],  # Simplified layer specification
        edge_dim=2,
        edge_hidden_dims=[256],
        edge_activation=(F.relu, nn.ReLU()),
        edge_final_activation=(F.relu, nn.ReLU()),
        gmf_activation=(F.relu, nn.ReLU())
    ):
        super(GMF_GCN, self).__init__()
        
        self.is_prelu = (gmf_activation[0] == F.prelu)
        
        if self.is_prelu:
            self.functional_activation = gmf_activation[0]
            self.module_activation = None
        else:
            self.functional_activation = gmf_activation[0]
            self.module_activation = gmf_activation[1]
            
        # Feature embeddings (use the last dimension as latent dim)
        latent_dim = gmf_hidden_dims[-1]
        self.feature_embedding = nn.Parameter(
            torch.Tensor(num_features, latent_dim)
        )
        nn.init.xavier_uniform_(self.feature_embedding)

        # Edge weight network
        self.edge_weight_net = EdgeWeightNetwork(
            edge_dim=edge_dim, 
            hidden_dims=edge_hidden_dims,
            activation=edge_activation,
            final_activation=edge_final_activation
        )

        # Create unified GCN layers list
        self.gcn_layers = nn.ModuleList()
        self.graph_norm_layers = nn.ModuleList()
        if self.is_prelu:
            self.prelu_layers = nn.ModuleList()
        
        # Add all layers in a single loop
        prev_dim = num_features
        for i, curr_dim in enumerate(gmf_hidden_dims):
            self.gcn_layers.append(
                GCNConv(
                    in_channels=prev_dim,
                    out_channels=curr_dim,
                    improved=True,
                    add_self_loops=True,
                )
            )
            self.graph_norm_layers.append(GraphNorm(curr_dim))
            if self.is_prelu:
                self.prelu_layers.append(nn.PReLU(num_parameters=curr_dim))
            prev_dim = curr_dim

    def forward(self, features, edge_index, edge_attr, mask):
        # Compute edge weights from edge attributes
        edge_weight = self.edge_weight_net(edge_attr)
        
        # Apply graph convolutions with consistent pattern for all layers
        h = features
        for i, (conv, norm) in enumerate(zip(self.gcn_layers, self.graph_norm_layers)):
            h = conv(h, edge_index, edge_weight=edge_weight)
            h = norm(h)
            
            if self.is_prelu:
                h = self.prelu_layers[i](h)
            else:
                h = self.functional_activation(h)

        # Store the refined node embeddings
        node_latent = h

        # Reconstruct the full features matrix
        reconstructed_matrix = torch.matmul(node_latent, self.feature_embedding.t())

        return reconstructed_matrix, node_latent


class BOD_Prediction_GCN(torch.nn.Module):
    """
    Model for BOD prediction using imputed environmental features.
    """
    def __init__(
        self,
        num_features,
        hidden_dims=[64, 64],
        output_dim=1,
        dropout_rate=0.2,
        edge_dim=2,
        edge_hidden_dims=[16],
        edge_activation=(F.relu, nn.ReLU()),
        edge_final_activation=(F.sigmoid, nn.Sigmoid()),
        gnn_activation=(F.relu, nn.ReLU())
    ):
        super(BOD_Prediction_GCN, self).__init__()

        self.is_prelu = (gnn_activation[0] == F.prelu)
        
        if self.is_prelu:
            self.functional_activation = gnn_activation[0]
            self.module_activation = None
        else:
            self.functional_activation = gnn_activation[0]
            self.module_activation = gnn_activation[1]
        
        # Edge weight network
        self.edge_weight_net = EdgeWeightNetwork(
            edge_dim=edge_dim, 
            hidden_dims=edge_hidden_dims,
            activation=edge_activation,
            final_activation=edge_final_activation
        )

        # Dynamically create GCN layers based on hidden_dims
        self.gcn_layers = nn.ModuleList()
        self.graph_norm_layers = nn.ModuleList()
        if self.is_prelu:
            self.prelu_layers = nn.ModuleList()
            
        # First layer
        prev_dim = num_features
        curr_dim = hidden_dims[0] if hidden_dims else num_node_features
        
        self.gcn_layers.append(
            GCNConv(
                in_channels=prev_dim,
                out_channels=curr_dim,
                improved=True,
                add_self_loops=True,
            )
        )
        self.graph_norm_layers.append(GraphNorm(curr_dim))
        if self.is_prelu:
            self.prelu_layers.append(nn.PReLU(num_parameters=curr_dim))

        # Additional layers
        for i in range(1, len(hidden_dims)):
            prev_dim = curr_dim
            curr_dim = hidden_dims[i]
            
            self.gcn_layers.append(
                GCNConv(
                    in_channels=prev_dim,
                    out_channels=curr_dim,
                    improved=True,
                    add_self_loops=True,
                )
            )
            self.graph_norm_layers.append(GraphNorm(curr_dim))
            if self.is_prelu:
                self.prelu_layers.append(nn.PReLU(num_parameters=curr_dim))

        # MLP for final prediction
        mlp_layers = []
        current_dim = hidden_dims[-1] if hidden_dims else num_node_features
        
        # Dynamically create MLP layers before output
        mlp_hidden_dims = [current_dim // 2, current_dim // 4]
        for h_dim in mlp_hidden_dims:
            mlp_layers.extend([
                nn.Linear(current_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            current_dim = h_dim

        # Final output layer
        mlp_layers.append(nn.Linear(current_dim, output_dim))
        mlp_layers.append(nn.Sigmoid())

        self.mlp = nn.Sequential(*mlp_layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, edge_index, edge_attr, batch=None):
        # Compute edge weights from edge attributes 
        edge_weight = self.edge_weight_net(edge_attr)

        # Apply GCN layers
        h = x
        for i, (conv, norm) in enumerate(zip(self.gcn_layers, self.graph_norm_layers)):
            h = conv(h, edge_index, edge_weight=edge_weight)
            h = norm(h)
            
            # Apply activation function
            if self.is_prelu:
                # For PReLU, use the corresponding layer-specific PReLU module
                h = self.prelu_layers[i](h)
            else:
                # For other activations, use the functional version
                h = self.functional_activation(h)
                
            h = F.dropout(h, p=0.2, training=self.training)

        node_predictions = self.mlp(h)

        return node_predictions

    def predict(self, data):
        """
        Convenience method for making predictions.
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(
                data.x,
                data.edge_index,
                data.edge_attr,
                data.batch if hasattr(data, "batch") else None,
            )

        return predictions


class JointGMF_GNN_Model(nn.Module):
    """
    Joint model combining GMF for imputation and GNN for BOD prediction.
    """
    def __init__(
        self,
        num_features,
        gmf_hidden_dims=[5, 10, 15],
        gmf_activation=(F.relu, nn.ReLU()),
        gnn_hidden_dims=[512],
        output_dim=1,
        dropout_rate=0.3,
        gnn_activation=(F.tanh, nn.Tanh()),
        edge_dim=2,
        edge_hidden_dims=[256],
        edge_activation=(F.prelu, nn.PReLU()),
        edge_final_activation=(F.relu, nn.ReLU())
    ):
        super(JointGMF_GNN_Model, self).__init__()
        self.gmf = GMF_GCN(
            num_features,
            gmf_hidden_dims,
            edge_dim,
            edge_hidden_dims,
            edge_activation,
            edge_final_activation,
            gmf_activation
        )

        self.gnn = BOD_Prediction_GCN(
            num_features, 
            gnn_hidden_dims, 
            output_dim, 
            dropout_rate, 
            edge_dim, 
            edge_hidden_dims,
            edge_activation,
            edge_final_activation,
            gnn_activation
        )

    def parameters(self):
        return list(self.gmf.parameters()) + list(self.gnn.parameters())

    def to(self, device):
        self.gmf.to(device)
        self.gnn.to(device)
        return self

    def train_joint(
    self,
    train_loader,
    test_loader,
    optimizer,
    scheduler,
    device,
    num_epochs=1000,
    sea_state_indices=None,
    l1_lambda=0.001,
):
        """
        Joint training of GMF and GNN
        """
        scaler = GradScaler()
        # Store losses
        losses = {"train_gmf_l1": [], "train_gnn_l1": [], "test_gmf_l1": [], "test_gnn_l1": [], "test_gmf_mse": [], "test_gnn_mse": []}
        best_test_gnn_loss = float("inf")
        best_model_state = None
    
        for epoch in range(num_epochs):
            # Set models to training mode
            self.gmf.train()
            self.gnn.train()
    
            train_gmf_loss_l1 = 0
            train_gnn_loss_l1 = 0
            num_batches = 0
    
            epoch_start_time = time.time()
    
            for batch_idx, batch in enumerate(train_loader):
                batch_start_time = time.time()
                batch = batch.to(device, non_blocking=True)
    
                # Zero gradients
                optimizer.zero_grad()
    
                # Extract data from batch
                ftrs_with_missing_train = batch.ftrs
                target_values_train = batch.target_values
                edge_index_train = batch.edge_index
                edge_attr_train = batch.edge_attr
                mask_train = batch.mask
    
                # Make a copy of features with missing values 
                ftrs_train = ftrs_with_missing_train.clone()
                
                with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    # Step 1: GMF forward pass - impute missing values
                    reconstructed_matrix, _ = self.gmf(
                        ftrs_train,
                        edge_index_train,
                        edge_attr_train,
                        mask_train,
                    )
    
                    # Step 2: Compute GMF loss (on observed entries)
                    gmf_loss_l1 = F.l1_loss(
                        reconstructed_matrix * mask_train,
                        ftrs_with_missing_train * mask_train,
                    )
                    
                    # Calculate L1 regularization term for feature embedding matrix
                    l1_reg = torch.norm(self.gmf.feature_embedding, p=1)
    
                    # Add L1 regularization to GMF loss
                    gmf_loss_with_reg = gmf_loss_l1 + l1_lambda * l1_reg
                    
                    # Step 3: Create full feature matrix (imputed values where missing, original values where observed)
                    full_ftrs_train = (
                        ftrs_with_missing_train * mask_train
                        + reconstructed_matrix * (1 - mask_train)
                    )
    
                    # Handle categorical features
                    if sea_state_indices is not None:
                        # Create a mask for samples where all sea state indices are missing
                        missing_sea_state = torch.all(mask_train[:, sea_state_indices] == 0, dim=1)
                        
                        # Get probabilities for all nodes at once for sea state categories
                        probs = reconstructed_matrix[:, sea_state_indices]
                        
                        # Get max indices for each row (vectorized)
                        max_indices = torch.argmax(probs, dim=1)
                        
                        # Create one-hot encoding (vectorized)
                        for i, idx in enumerate(sea_state_indices):
                            # Set where that index is the max for missing sea states
                            full_ftrs_train[missing_sea_state, idx] = (max_indices[missing_sea_state] == i).float()
    
                    # Step 4: GNN forward pass for BOD prediction
                    bod_pred = self.gnn(
                        full_ftrs_train, edge_index_train, edge_attr_train
                    )
    
                    # Step 5: Compute GNN loss
                    gnn_loss_l1 = F.l1_loss(bod_pred, target_values_train)
    
                    # combined_loss = 0.7 * gnn_loss_l1 + 0.3 * gmf_loss_with_reg
                    combined_loss = gnn_loss_l1
                    
                # Step 6: Backward pass 
                scaler.scale(combined_loss).backward()
                
                # Add gradient unscaling and clipping here
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                                
                # Step 7: Update weights
                scaler.step(optimizer)
                scaler.update()
                
                # Step 8: Update learning rate
                scheduler.step()
    
                # Accumulate losses
                train_gmf_loss_l1 += gmf_loss_l1.item()
                train_gnn_loss_l1 += gnn_loss_l1.item()
    
                num_batches += 1
                batch_end_time = time.time()
                print(
                    f"Batch {num_batches} processed in {batch_end_time - batch_start_time:.2f} seconds"
                )
    
            # Average training losses over all batches
            train_gmf_loss_l1 /= num_batches
            train_gnn_loss_l1 /= num_batches
    
            # Store training losses
            losses["train_gmf_l1"].append(train_gmf_loss_l1)
            losses["train_gnn_l1"].append(train_gnn_loss_l1)
    
            # Evaluate on test data every 20 epochs
            if (epoch + 1) % 20 == 0:
                with torch.amp.autocast('cuda', enabled=False):
                    test_losses, full_ftrs_test, gmf_bias, bod_preds = self.test_joint(
                        test_loader, device, sea_state_indices
                    )
                losses["test_gmf_l1"].append(test_losses["gmf_l1"])
                losses["test_gnn_l1"].append(test_losses["gnn_l1"])
                losses["test_gmf_mse"].append(test_losses["gmf_mse"])
                losses["test_gnn_mse"].append(test_losses["gnn_mse"])
    
                print(
                    f"Epoch {epoch+1}/{num_epochs}, "
                    f"Train GMF Loss (L1): {train_gmf_loss_l1:.6f}, "
                    f"Train GNN Loss (L1): {train_gnn_loss_l1:.6f}, "
                    f'Test GMF Loss (L1): {test_losses["gmf_l1"]:.6f}, '
                    f'Test GMF Loss (MSE): {test_losses["gmf_mse"]:.6f}, '
                    f'Test GNN Loss (L1): {test_losses["gnn_l1"]:.6f}, '
                    f'Test GNN Loss (MSE): {test_losses["gnn_mse"]:.6f}'
                )
    
                # Save the model with the lowest test GNN loss
                if test_losses["gnn_l1"] < best_test_gnn_loss:
                    best_test_gnn_loss = test_losses["gnn_l1"]
                    best_model_state = {
                        "gmf_state_dict": self.gmf.state_dict(),
                        "gnn_state_dict": self.gnn.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch + 1,
                        "full_ftrs_test": full_ftrs_test,
                        "bod_preds": bod_preds,
                    }
                    torch.save(best_model_state, "best_joint_model.pth")
            else:
                print(
                    f"Epoch {epoch+1}/{num_epochs}, "
                    f"Train GMF Loss (L1): {train_gmf_loss_l1:.6f}, "
                    f"Train GNN Loss (L1): {train_gnn_loss_l1:.6f}"
                )
    
            epoch_end_time = time.time()
            print(
                f"Epoch {epoch+1} processed in {epoch_end_time - epoch_start_time:.2f} seconds"
            )
        print(f"Training complete. Best test GNN Loss (L1): {best_test_gnn_loss}")
        return losses, best_model_state

    def test_joint(self, test_loader, device, sea_state_indices=None):
        # Set models to evaluation mode
        self.gmf.eval()
        self.gnn.eval()
    
        test_losses = {"gmf_l1": 0, "gnn_l1": 0, "gmf_mse": 0, "gnn_mse": 0}
        num_batches = 0
    
        # Preallocate tensors to store full results
        total_num_nodes = test_loader.data.ftrs.size(0)  # Get total number of nodes from the dataset
        feature_dim = test_loader.data.ftrs.size(1)
        
        full_ftrs_test = torch.zeros(total_num_nodes, feature_dim, device=device)
        gmf_bias = torch.zeros(total_num_nodes, feature_dim, device=device)
        bod_preds = torch.zeros(total_num_nodes, 1, device=device, dtype=torch.float32)
    
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                batch = batch.to(device, non_blocking=True)
    
                # Store the original node indices for this batch
                batch_node_indices = batch.n_id if hasattr(batch, 'n_id') else torch.arange(
                    batch_idx * test_loader.batch_size, 
                    min((batch_idx + 1) * test_loader.batch_size, total_num_nodes), 
                    device=device
                )
    
                # Extract data from batch
                ftrs_with_missing_test = batch.ftrs
                target_values_test = batch.target_values
                edge_index_test = batch.edge_index
                edge_attr_test = batch.edge_attr
                mask_test = batch.mask
    
                # Ensure consistent dtype
                ftrs_with_missing_test = ftrs_with_missing_test.float()
                target_values_test = target_values_test.float()
                edge_attr_test = edge_attr_test.float()
                mask_test = mask_test.float()
    
                # Step 1: GMF forward pass - impute missing values
                reconstructed_matrix, _ = self.gmf(
                    ftrs_with_missing_test,
                    edge_index_test,
                    edge_attr_test,
                    mask_test,
                )
    
                # Step 2: Compute GMF loss (on observed entries)
                gmf_loss_mse = F.mse_loss(
                    reconstructed_matrix * mask_test,
                    ftrs_with_missing_test * mask_test,
                )
                
                gmf_loss_l1 = F.l1_loss(
                    reconstructed_matrix * mask_test,
                    ftrs_with_missing_test * mask_test,
                )
                # imputation bias on observed indices
                gmf_bias_batch = reconstructed_matrix * mask_test - ftrs_with_missing_test * mask_test
                
                # Step 3: Create full feature matrix (imputed values where missing, original values where observed)
                full_ftrs_test_batch = (
                    ftrs_with_missing_test * mask_test
                    + reconstructed_matrix * (1 - mask_test)
                )
    
                # Handle categorical features
                if sea_state_indices is not None:
                    # Create a mask for samples where all sea state indices are missing
                    missing_sea_state = torch.all(mask_test[:, sea_state_indices] == 0, dim=1)
                    
                    # Get probabilities for all nodes at once for sea state categories
                    probs = reconstructed_matrix[:, sea_state_indices]
                    
                    # Get max indices for each row (vectorized)
                    max_indices = torch.argmax(probs, dim=1)
                    
                    # Create one-hot encoding (vectorized)
                    for i, idx in enumerate(sea_state_indices):
                        # Set where that index is the max for missing sea states
                        full_ftrs_test_batch[missing_sea_state, idx] = (max_indices[missing_sea_state] == i).float()
                
                # Step 4: GNN forward pass for BOD prediction
                bod_pred_batch = self.gnn(full_ftrs_test_batch, edge_index_test, edge_attr_test)
    
                # Ensure bod_pred_batch is float32 and matches the preallocated tensor
                bod_pred_batch = bod_pred_batch.float()
    
                # Step 5: Compute GNN loss
                gnn_loss_mse = F.mse_loss(bod_pred_batch, target_values_test)
                gnn_loss_l1 = F.l1_loss(bod_pred_batch, target_values_test)
                                        
                # Accumulate losses
                test_losses["gmf_l1"] += gmf_loss_l1.item()
                test_losses["gnn_l1"] += gnn_loss_l1.item()
                
                test_losses["gmf_mse"] += gmf_loss_mse.item()
                test_losses["gnn_mse"] += gnn_loss_mse.item()
    
                # Save results to preallocated tensors using original node indices
                full_ftrs_test[batch_node_indices] = full_ftrs_test_batch
                gmf_bias[batch_node_indices] = gmf_bias_batch
                bod_preds[batch_node_indices] = bod_pred_batch
    
                num_batches += 1
    
        # Average losses over all batches
        test_losses["gmf_l1"] /= num_batches
        test_losses["gnn_l1"] /= num_batches
        test_losses["gmf_mse"] /= num_batches
        test_losses["gnn_mse"] /= num_batches
    
        print(f"bod_preds shape: {bod_preds.shape}")
        
        return test_losses, full_ftrs_test, gmf_bias, bod_preds


def statistics(actual, preds, num_ftrs, scaler, ci=95):
    """
    Calculate statistics for predictions in original units (MG/L)
    
    Args:
        actual: Actual values (in original scale)
        preds: Predicted values (in original scale)
        ci: Confidence interval percentage (default 95%)
    
    Returns:
        Dict containing:
        - mean_error: Average prediction error
        - std_error: Standard deviation of prediction error
        - lower_bound: Lower bound of confidence interval
        - upper_bound: Upper bound of confidence interval
        - mape: Mean absolute percent error
        - r2: R-Squared score
        - r2_adj: Adjusted R-Squared score
        - bod_values: Actual BOD values
        - bod_preds: Predicted BOD values from GNN
    """
    bod_min = scaler.data_min_[6]
    bod_max = scaler.data_max_[6]
    
    print(f"BOD min: {bod_min}")
    print(f"BOD max: {bod_max}")
    
    bod_values = actual * (bod_max - bod_min) + bod_min
    bod_predictions = preds * (bod_max - bod_min) + bod_min

    r2 = r2_score(bod_predictions, bod_values)
    r2_adj = r2_score(bod_predictions, bod_values, num_regressors=num_ftrs)
    
    if torch.is_tensor(bod_values):
        bod_values = bod_values.cpu().numpy()
    if torch.is_tensor(bod_predictions):
        bod_predictions = bod_predictions.cpu().numpy()
    
    # Flatten the arrays to ensure 1D
    actual = bod_values.flatten()
    preds = bod_predictions.flatten()
    
    # Calculate individual errors
    errors = bod_values - bod_predictions
    
    # Calculate key statistical measures
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    
    # Calculate confidence interval using standard error
    n = len(errors)
    
    # t-value for desired confidence interval
    t_value = stats.t.ppf((1 + ci/100) / 2, df=n-1)
    
    # Margin of error
    margin_of_error = t_value * (std_error / np.sqrt(n))
    
    # Lower and upper bounds
    lower_bound = mean_error - margin_of_error
    upper_bound = mean_error + margin_of_error
    
    # Mean Absolute Percentage Error
    mape = np.sum((np.abs(errors) / bod_values)) / n * 100
    
    # Print detailed error analysis
    print("\nError Analysis:")
    print(f"Mean Prediction Error: {mean_error:.4f} MG/L")
    print(f"Standard Error: {std_error:.4f} MG/L")
    print(f"{ci}% Confidence Interval: {lower_bound:.4f} to {upper_bound:.4f} MG/L")
    print(f"MAPE: {mape:.2f}%")
    print(f"R-Squared: {r2:.4f}")
    print(f"Adjusted R-Squared: {r2_adj:.4f}")
    
    return {
        "mean_error": mean_error,
        "std_error": std_error,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "mape": mape,
        "r2": r2,
        "r2_adj": r2_adj,
        "bod_values": bod_values,
        "bod_preds": bod_predictions
    }

def create_neighbor_loader(data, batch_size, num_neighbors, shuffle=False, seed=0):
    """
    Create a NeighborLoader for large, dense graphs.
    This samples a limited number of neighbors per node to make computation feasible.

    Args:
        data: PyG Data object
        batch_size: Number of nodes per batch
        num_neighbors: Number of neighbors to sample per node

    Returns:
        NeighborLoader object
    """
    # Create a generator with fixed seed
    generator = torch.Generator()
    generator.manual_seed(seed)
    
    # Define worker init function
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        
    loader = NeighborLoader(
        data,
        num_neighbors=[num_neighbors, num_neighbors - 5],
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        worker_init_fn=worker_init_fn,
        generator=generator
    )
    return loader


def main(args):
    seed = 0
    # Set seeds for all RNGs
    torch_geometric.seed_everything(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Extract train and test data
    print("Loading Data...")
    
    # Modified data loading to support custom train/test sets
    train_data = torch.load(args.train_data, weights_only=False)
    test_data = torch.load(args.test_data, weights_only=False)

    sea_state_indices = train_data.sea_state_indices

    # Fill NaN values with 0s in sparse features
    train_data.ftrs = torch.nan_to_num(train_data.ftrs, nan=0.0)
    test_data.ftrs = torch.nan_to_num(test_data.ftrs, nan=0.0)

    # Get activation functions
    gmf_activation = get_activation_function(args.gmf_activation)
    gnn_activation = get_activation_function(args.gnn_activation)
    edge_activation = get_activation_function(args.edge_activation)
    edge_final_activation = get_activation_function(args.edge_final_activation)

    # Ensure num_node_features and num_env_features are correctly set
    num_features = train_data.ftrs.shape[1]

    train_data = train_data.to(device)
    test_data = test_data.to(device)

    # Explicitly set num_nodes attribute
    train_data.num_nodes = train_data.ftrs.size(0)
    test_data.num_nodes = test_data.ftrs.size(0)

    
    # Create model with parsed arguments
    print("Creating Model...")
    joint_model = JointGMF_GNN_Model(
        num_features=num_features,
        gmf_hidden_dims=args.gmf_layers,
        gmf_activation=gmf_activation,
        gnn_hidden_dims=args.gnn_layers,
        output_dim=train_data.target_values.shape[1],
        dropout_rate=args.dropout,
        gnn_activation=gnn_activation,
        edge_dim=train_data.edge_attr.shape[1],
        edge_hidden_dims=args.edge_layers,
        edge_activation=edge_activation,
        edge_final_activation=edge_final_activation,
    ).to(device)
    

    # Create NeighborLoaders
    print("Creating Data Loaders...")
    train_loader = create_neighbor_loader(train_data, batch_size=args.batch_size, num_neighbors=args.num_neighbors, shuffle=True, seed=seed)
    test_loader = create_neighbor_loader(test_data, batch_size=args.batch_size, num_neighbors=args.num_neighbors, shuffle=False, seed=seed)
    
    # Create optimizer & scheduler
    optimizer = AdamW(joint_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.max_lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
        div_factor=25.0,
        final_div_factor=10000.0,
        anneal_strategy="cos",
        three_phase=False,
    )

    # Train model
    print("Starting Training...")
    losses, best_model_state = joint_model.train_joint(
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=args.epochs,
        sea_state_indices=sea_state_indices,
        l1_lambda=args.l1_lambda,
    )
    
    # Save losses to file
    losses_filename = f"losses_{os.path.splitext(os.path.basename(args.train_data))[0]}_{os.path.splitext(os.path.basename(args.test_data))[0]}_gmf({'-'.join(map(str,args.gmf_layers))}_{args.gmf_activation})_gnn({'-'.join(map(str,args.gnn_layers))}_{args.gnn_activation})_edge({args.edge_layers}_{args.edge_activation}_{args.edge_final_activation})_neighbors({args.num_neighbors}).pkl"

    with open(losses_filename, "wb") as f:
        pickle.dump(losses, f)
    print(f"Losses saved to {losses_filename}")

    
    print("Loading best model...")
    
    best_model = JointGMF_GNN_Model(
        num_features=num_features,
        gmf_hidden_dims=args.gmf_layers,
        gmf_activation=gmf_activation,
        gnn_hidden_dims=args.gnn_layers,
        output_dim=train_data.target_values.shape[1],
        dropout_rate=args.dropout,
        gnn_activation=gnn_activation,
        edge_dim=train_data.edge_attr.shape[1],
        edge_hidden_dims=args.edge_layers,
        edge_activation=edge_activation,
        edge_final_activation=edge_final_activation,
    ).to(device)
    
    best_model.gmf.load_state_dict(best_model_state["gmf_state_dict"])
    best_model.gnn.load_state_dict(best_model_state["gnn_state_dict"])
    
    print("Obtaining BOD predictions...")
    
    _, _, gmf_bias, bod_pred = best_model.test_joint(
        test_loader=test_loader,
        device=device,
        sea_state_indices=sea_state_indices
    )
    
    print("Calculating confidence interval...")
    train_scaler = joblib.load(args.feature_scaler)
    error_dict = statistics(actual=test_data.target_values, preds=bod_pred, num_ftrs=num_features, scaler=train_scaler, ci=95)

    # Save error dictionary to file
    error_dict_filename = f"error_dict_{os.path.splitext(os.path.basename(args.train_data))[0]}_{os.path.splitext(os.path.basename(args.test_data))[0]}_gmf({'-'.join(map(str,args.gmf_layers))}_{args.gmf_activation})_gnn({'-'.join(map(str,args.gnn_layers))}_{args.gnn_activation})_edge({args.edge_layers}_{args.edge_activation}_{args.edge_final_activation})_neighbors({args.num_neighbors}).pkl"

    with open(error_dict_filename, "wb") as f:
        pickle.dump(error_dict, f)
    print(f"Error dictionary saved to {error_dict_filename}")

    
    # Save gmf biases to file
    gmf_bias_filename = f"imp_bias_{os.path.splitext(os.path.basename(args.train_data))[0]}_{os.path.splitext(os.path.basename(args.test_data))[0]}_gmf({'-'.join(map(str,args.gmf_layers))}_{args.gmf_activation})_gnn({'-'.join(map(str,args.gnn_layers))}_{args.gnn_activation})_edge({args.edge_layers}_{args.edge_activation}_{args.edge_final_activation})_neighbors({args.num_neighbors}).pkl"
    
    torch.save(gmf_bias, gmf_bias_filename)
    print(f"\nImputation bias saved to {gmf_bias_filename}")
    
    return losses, error_dict, gmf_bias


def args():
    parser = argparse.ArgumentParser(description="Graph-based Matrix Factorization and Neural Network for Data Imputation and BOD Prediction")
    
    # Data loading arguments
    parser.add_argument('--train-data', type=str, default='graph_data/p0.1_train_data.pt', 
                        help='Path to training data file')
    parser.add_argument('--test-data', type=str, default='graph_data/p0.1_test_data.pt', 
                        help='Path to test data file')
    parser.add_argument('--feature-scaler', type=str, default='graph_data/p0.1_train_feature_scaler.joblib',
                       help='Path to feature scaler object')
    
    # Model architecture arguments
    parser.add_argument('--gmf-layers', type=int, nargs='+', default=[3, 6, 9, 12, 15], 
                        help='Hidden layer dimensions for GMF GCN layers')
    parser.add_argument('--gnn-layers', type=int, nargs='+', default=[512], 
                        help='Hidden layer dimensions for GNN')
    parser.add_argument('--edge-layers', type=int, nargs='+', default=[256], 
                        help='Hidden dimension for edge weight network')
    parser.add_argument('--gmf-activation', type=str, default='logsigmoid', 
                        choices=['linear', 'relu', 'elu', 'prelu', 'selu', 'gelu', 'swish', 'mish', 'softplus', 'sigmoid', 'logsigmoid', 'bentidentity', 'tanh', 'softsign'],
                        help='Activation function for GMF')    
    parser.add_argument('--gnn-activation', type=str, default='tanh', 
                        choices=['linear', 'relu', 'elu', 'prelu', 'selu', 'gelu', 'swish', 'mish', 'softplus', 'sigmoid', 'logsigmoid', 'bentidentity', 'tanh', 'softsign'],
                        help='Activation function for GNN')
    parser.add_argument('--edge-activation', type=str, default='prelu', 
                        choices=['linear', 'relu', 'elu', 'prelu', 'selu', 'gelu', 'swish', 'mish', 'softplus', 'sigmoid', 'logsigmoid', 'bentidentity', 'tanh', 'softsign'],
                        help='Intermediate activation function for edge weight network')
    parser.add_argument('--edge-final-activation', type=str, default='relu', 
                        choices=['relu', 'softplus', 'sigmoid'],
                        help='Final activation function for edge weight network (nonnegative range)')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=1000, 
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=217, 
                        help='Batch size for training (for 10 batches/epoch on p=0.1, use 217)')
    parser.add_argument('--learning-rate', type=float, default=0.001, 
                        help='Initial learning rate')
    parser.add_argument('--max-lr', type=float, default=0.003, 
                        help='Maximum learning rate for OneCycleLR')
    parser.add_argument('--weight-decay', type=float, default=1e-4, 
                        help='Weight decay for optimizer')
    parser.add_argument('--dropout', type=float, default=0.3, 
                        help='Dropout rate')
    parser.add_argument('--l1-lambda', type=float, default=0.001, 
                        help='L1 regularization strength')
    
    # Loader arguments
    parser.add_argument('--num-neighbors', type=int, default=50, 
                        help='Number of neighbors to sample per node')

    return parser.parse_args()

if __name__ == "__main__":
    # Uncomment to profile: 
    main(args())
