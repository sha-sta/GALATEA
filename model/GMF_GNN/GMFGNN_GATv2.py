import pickle
import time
import cProfile
import pstats

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW, lr_scheduler
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.norm import GraphNorm


class GMF_GATv2(torch.nn.Module):
    """
    Graph Neural Network-assisted Matrix Factorization using GATv2Conv.
    This model imputes missing values in environmental variables by leveraging
    the graph structure and edge features.
    """
    def __init__(
        self,
        num_node_features,
        num_env_features,
        hidden_dim=64,
        latent_dim=32,
        edge_dim=2,
        heads=4,
        dropout=0.2,
    ):
        super(GMF_GATv2, self).__init__()

        # Combined input projection (node features + partially observed env features)
        self.input_projection = nn.Sequential(
            nn.Linear(num_node_features + num_env_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Environmental feature embeddings
        self.feature_embedding = nn.Parameter(
            torch.Tensor(num_env_features, latent_dim)
        )
        nn.init.xavier_uniform_(self.feature_embedding)

        # First GATv2Conv layer
        # Using edge_dim to incorporate edge attributes directly in the attention mechanism
        self.conv1 = GATv2Conv(
            in_channels=latent_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )

        # Graph normalization for first layer
        self.graph_norm1 = GraphNorm(hidden_dim)

        # Second GATv2Conv layer
        self.conv2 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=latent_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout,
            add_self_loops=True,
        )

        # Graph normalization for second layer
        self.graph_norm2 = GraphNorm(latent_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features, env_features, edge_index, edge_attr, mask):
        """
        Forward pass using both node features and partially observed environmental features.

        Args:
            node_features: Node features tensor [num_nodes, num_node_features]
            env_features: Environmental features tensor (with missing values filled) [num_nodes, num_env_features]
            edge_index: Edge index tensor [2, num_edges]
            edge_attr: Edge attributes tensor [num_edges, edge_dim]
            mask: Binary mask indicating observed entries (1 = observed, 0 = missing) [num_nodes, num_env_features]

        Returns:
            reconstructed_matrix: Imputed environmental features matrix [num_nodes, num_env_features]
            node_latent: Node latent representations after graph convolution
        """
        # Combine node features with partially observed environmental features
        combined_features = torch.cat([node_features, env_features], dim=1)

        # Project combined features to latent space
        x = self.input_projection(combined_features)  # [num_nodes, latent_dim]

        # Apply graph convolutions to refine node embeddings
        # GATv2Conv uses edge_attr directly in its attention mechanism
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.graph_norm1(x)
        x = F.elu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = self.graph_norm2(x)
        x = F.elu(x)

        # Store the refined node embeddings
        node_latent = x  # [num_nodes, latent_dim]

        # Reconstruct the full features matrix
        reconstructed_matrix = torch.matmul(node_latent, self.feature_embedding.t())

        return reconstructed_matrix, node_latent


class BOD_Prediction_GATv2(torch.nn.Module):
    """
    Model for BOD prediction using imputed environmental features with GATv2Conv.
    """
    def __init__(
        self,
        num_node_features,
        hidden_dim=64,
        output_dim=1,
        dropout_rate=0.2,
        edge_dim=2,
        heads=4,
    ):
        super(BOD_Prediction_GATv2, self).__init__()

        # First GATv2Conv layer
        self.conv1 = GATv2Conv(
            in_channels=num_node_features,
            out_channels=hidden_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout_rate,
            add_self_loops=True,
        )

        # Graph normalization for first layer
        self.graph_norm1 = GraphNorm(hidden_dim)

        # Second GATv2Conv layer
        self.conv2 = GATv2Conv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            edge_dim=edge_dim,
            dropout=dropout_rate,
            add_self_loops=True,
        )

        # Graph normalization for second layer
        self.graph_norm2 = GraphNorm(hidden_dim)

        # MLP for final prediction
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid(),
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x, edge_index, edge_attr, batch=None):
        """
        Forward pass through the GNN.

        Args:
            x: Node features tensor [num_nodes, num_node_features]
            edge_index: Edge index tensor [2, num_edges]
            edge_attr: Edge attributes tensor [num_edges, edge_dim]
            batch: Optional batch assignment tensor [num_nodes]
                   (needed for batched data or graph-level predictions)

        Returns:
            node_predictions: BOD predictions for each node [num_nodes, 1]
        """
        # First GATv2Conv layer
        h = self.conv1(x, edge_index, edge_attr=edge_attr)
        h = self.graph_norm1(h)
        h = F.elu(h)
        h = F.dropout(h, p=0.2, training=self.training)

        # Second GATv2Conv layer
        h = self.conv2(h, edge_index, edge_attr=edge_attr)
        h = self.graph_norm2(h)
        h = F.elu(h)
        h = F.dropout(h, p=0.2, training=self.training)

        node_predictions = self.mlp(h)

        return node_predictions

    def predict(self, data):
        """
        Convenience method for making predictions.

        Args:
            data: PyG Data object with x, edge_index, and edge_attr

        Returns:
            predictions: BOD predictions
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
        num_node_features,
        num_env_features,
        gmf_hidden_dim=64,
        gmf_latent_dim=32,
        gnn_hidden_dim=64,
        output_dim=1,
        dropout_rate=0.2,
        edge_dim=2,
        heads=4,
    ):
        super(JointGMF_GNN_Model, self).__init__()
        self.gmf = GMF_GATv2(
            num_node_features,
            num_env_features,
            gmf_hidden_dim,
            gmf_latent_dim,
            edge_dim,
            heads,
            dropout_rate,
        )

        num_features = num_node_features + num_env_features  # Combined input feature
        self.gnn = BOD_Prediction_GATv2(
            num_features, gnn_hidden_dim, output_dim, dropout_rate, edge_dim, heads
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
        losses = {"train_gmf": [], "train_gnn": [], "test_gmf": [], "test_gnn": []}
        best_test_gnn_loss = float("inf")
        best_model_state = None

        for epoch in range(num_epochs):
            # Set models to training mode
            self.gmf.train()
            self.gnn.train()
    
            train_gmf_loss = 0
            train_gnn_loss = 0
            num_batches = 0
    
            epoch_start_time = time.time()
    
            for batch_idx, batch in enumerate(train_loader):
                batch_start_time = time.time()
                batch = batch.to(device, non_blocking=True)
    
                # Zero gradients
                optimizer.zero_grad()
    
                # Extract data from batch
                complete_ftrs_train = batch.complete_ftrs
                sparse_ftrs_with_missing_train = batch.sparse_ftrs
                target_values_train = batch.target_values
                edge_index_train = batch.edge_index
                edge_attr_train = batch.edge_attr
                mask_train = batch.mask
    
                sparse_ftrs_train = sparse_ftrs_with_missing_train.clone()
                
                with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    # Step 1: GMF forward pass - impute missing values
                    reconstructed_matrix, _ = self.gmf(
                        complete_ftrs_train,
                        sparse_ftrs_train,
                        edge_index_train,
                        edge_attr_train,
                        mask_train,
                    )

                    # Step 2: Compute GMF loss (on observed entries)
                    gmf_loss = F.mse_loss(
                        reconstructed_matrix * mask_train,
                        sparse_ftrs_with_missing_train * mask_train,
                    )

                    # Calculate L1 regularization term for feature embedding matrix
                    l1_reg = torch.norm(self.gmf.feature_embedding, p=1)

                    # Add L1 regularization to GMF loss
                    gmf_loss_with_reg = gmf_loss + l1_lambda * l1_reg
                    
                    # Step 3: Create full feature matrix
                    sparse_ftrs_train = (
                        sparse_ftrs_with_missing_train * mask_train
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
                            sparse_ftrs_train[missing_sea_state, idx] = (max_indices[missing_sea_state] == i).float()

                    # Concatenate sparse and complete features
                    full_ftrs_train = torch.cat(
                        (complete_ftrs_train, sparse_ftrs_train), dim=1
                    )
    
                    # Step 4: GNN forward pass for BOD prediction
                    bod_pred = self.gnn(
                        full_ftrs_train, edge_index_train, edge_attr_train
                    )
    
                    # Step 5: Compute GNN loss
                    gnn_loss = F.mse_loss(bod_pred, target_values_train)

                    combined_loss = 0.7 * gnn_loss + 0.3 * gmf_loss_with_reg
                    # combined_loss = gnn_loss  # Or use the combined approach above
                    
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
                train_gmf_loss += gmf_loss.item()
                train_gnn_loss += gnn_loss.item()
    
                num_batches += 1
                batch_end_time = time.time()
                print(
                    f"Batch {num_batches} processed in {batch_end_time - batch_start_time:.2f} seconds"
                )
    
            # Average training losses over all batches
            train_gmf_loss /= num_batches
            train_gnn_loss /= num_batches
    
            # Store training losses
            losses["train_gmf"].append(train_gmf_loss)
            losses["train_gnn"].append(train_gnn_loss)
    
            # Evaluate on test data every 20 epochs
            if (epoch + 1) % 20 == 0:
                test_losses, full_ftrs_test, bod_preds = self.test_joint(
                    test_loader, device, sea_state_indices
                )
                losses["test_gmf"].append(test_losses["gmf"])
                losses["test_gnn"].append(test_losses["gnn"])
    
                print(
                    f"Epoch {epoch+1}/{num_epochs}, "
                    f"Train GMF Loss: {train_gmf_loss:.6f}, "
                    f"Train GNN Loss: {train_gnn_loss:.6f}, "
                    f'Test GMF Loss: {test_losses["gmf"]:.6f}, '
                    f'Test GNN Loss: {test_losses["gnn"]:.6f}'
                )
    
                # Save the model with the lowest test GNN loss
                if test_losses["gnn"] < best_test_gnn_loss:
                    best_test_gnn_loss = test_losses["gnn"]
                    best_model_state = {
                        "gmf_state_dict": self.gmf.state_dict(),
                        "gnn_state_dict": self.gnn.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch + 1,
                        "full_ftrs_test": full_ftrs_test,
                        "bod_preds": bod_preds,
                    }
                    torch.save(best_model_state, "best_model_gatv2.pth")
            else:
                print(
                    f"Epoch {epoch+1}/{num_epochs}, "
                    f"Train GMF Loss: {train_gmf_loss:.6f}, "
                    f"Train GNN Loss: {train_gnn_loss:.6f}"
                )
    
            epoch_end_time = time.time()
            print(
                f"Epoch {epoch+1} processed in {epoch_end_time - epoch_start_time:.2f} seconds"
            )
    
        return losses

    def test_joint(self, test_loader, device, sea_state_indices=None):

        # Set models to evaluation mode
        self.gmf.eval()
        self.gnn.eval()

        test_losses = {"gmf": 0, "gnn": 0}
        num_batches = 0

        with torch.no_grad():

            for batch_idx, batch in enumerate(test_loader):
                batch = batch.to(device, non_blocking=True)

                complete_ftrs_test = batch.complete_ftrs.to(device)
                sparse_ftrs_with_missing_test = batch.sparse_ftrs.to(device)
                target_values_test = batch.target_values.to(device)
                edge_index_test = batch.edge_index.to(device)
                edge_attr_test = batch.edge_attr.to(device)
                mask_test = batch.mask.to(device)

                sparse_ftrs_test = sparse_ftrs_with_missing_test.clone()

                with autocast("cuda"):
                    # Step 1: GMF forward pass - impute missing values
                    reconstructed_matrix, _ = self.gmf(
                        complete_ftrs_test,
                        sparse_ftrs_test,
                        edge_index_test,
                        edge_attr_test,
                        mask_test,
                    )

                    # Step 2: Compute GMF loss (on observed entries)
                    gmf_loss = F.mse_loss(
                        reconstructed_matrix * mask_test,
                        sparse_ftrs_with_missing_test * mask_test,
                    )

                    # Step 3: Create full feature matrix (imputed values where missing, original values where observed)
                    sparse_ftrs_test = (
                        sparse_ftrs_with_missing_test * mask_test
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
                            sparse_ftrs_test[missing_sea_state, idx] = (max_indices[missing_sea_state] == i).float()

                    
                    # concatenate sparse and complete features to form full feature matrix
                    full_ftrs_test = torch.cat(
                        (complete_ftrs_test, sparse_ftrs_test), dim=1
                    )

                    # Step 4: GNN forward pass for BOD prediction
                    bod_pred = self.gnn(full_ftrs_test, edge_index_test, edge_attr_test)

                    # Step 5: Compute GNN loss
                    gnn_loss = F.mse_loss(bod_pred, target_values_test)

                # Accumulate losses
                test_losses["gmf"] += gmf_loss.item()
                test_losses["gnn"] += gnn_loss.item()
                num_batches += 1

        # Average losses over all batches
        test_losses["gmf"] /= num_batches
        test_losses["gnn"] /= num_batches

        return test_losses, full_ftrs_test, bod_pred


def create_neighbor_loader(data, batch_size, num_neighbors):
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
    loader = NeighborLoader(
        data,
        num_neighbors=[num_neighbors, num_neighbors - 5],
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )
    return loader


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Extract train and test data
    print("Loading Data...")
    train_data = torch.load("train_zero_data.pt", weights_only=False)
    test_data = torch.load("test_zero_data.pt", weights_only=False)
    sea_state_indices = train_data.sea_state_indices

    # Fill NaN values with 0s in sparse features
    train_data.sparse_ftrs = torch.nan_to_num(train_data.sparse_ftrs, nan=0.0)
    test_data.sparse_ftrs = torch.nan_to_num(test_data.sparse_ftrs, nan=0.0)

    # Verify data shapes
    print("Train data shapes:")
    print(f"  complete_ftrs: {train_data.complete_ftrs.shape}")
    print(f"  sparse_ftrs: {train_data.sparse_ftrs.shape}")
    print(f"  target_values: {train_data.target_values.shape}")
    print(f"  edge_index: {train_data.edge_index.shape}")
    print(f"  edge_attr: {train_data.edge_attr.shape}")
    print(f"  mask: {train_data.mask.shape}")

    print("Test data shapes:")
    print(f"  complete_ftrs: {test_data.complete_ftrs.shape}")
    print(f"  sparse_ftrs: {test_data.sparse_ftrs.shape}")
    print(f"  target_values: {test_data.target_values.shape}")
    print(f"  edge_index: {test_data.edge_index.shape}")
    print(f"  edge_attr: {test_data.edge_attr.shape}")
    print(f"  mask: {test_data.mask.shape}")

    # Ensure num_node_features and num_env_features are correctly set
    num_node_features = train_data.complete_ftrs.shape[1]
    num_env_features = train_data.sparse_ftrs.shape[1]

    train_data = train_data.to(device)
    test_data = test_data.to(device)

    # Explicitly set num_nodes attribute
    train_data.num_nodes = train_data.complete_ftrs.size(0)
    test_data.num_nodes = test_data.complete_ftrs.size(0)

    # Create model
    print("Creating Model...")
    joint_model = JointGMF_GNN_Model(
        num_node_features=num_node_features,
        num_env_features=num_env_features,
        gmf_hidden_dim=64,
        gmf_latent_dim=32,
        gnn_hidden_dim=64,
        output_dim=train_data.target_values.shape[1],
        dropout_rate=0.3,
        edge_dim=train_data.edge_attr.shape[1],
        heads=4,  # Multi-head attention
    ).to(device)

    # Create NeighborLoaders
    print("Creating Data Loaders...")
    train_loader = create_neighbor_loader(train_data, batch_size=256, num_neighbors=15)
    test_loader = create_neighbor_loader(test_data, batch_size=256, num_neighbors=15)
    
    # Create optimizer & scheduler
    optimizer = AdamW(joint_model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.003,
        epochs=1000,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
        div_factor=25.0,
        final_div_factor=10000.0,
        anneal_strategy="cos",
        three_phase=False,
    )

    # Train model
    print("Starting Training...")
    losses = joint_model.train_joint(
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=1000,
        sea_state_indices=sea_state_indices,
        l1_lambda=0.001,
    )

    # Save losses to file
    with open("losses_gatv2_p0.0_increase_pct&epochs.pkl", "wb") as f:
        pickle.dump(losses, f)
    print("Training complete. Losses saved to losses_gatv2_p0.0_increase_pct&epochs.pkl")

    return losses


if __name__ == "__main__":
    train()