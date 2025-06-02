import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler # Could use this for graph construction, but data is already RobustScaled
from sklearn.neighbors import kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.sparse import coo_matrix
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool # Added global_mean_pool as an example of pooling
from torch_geometric.utils import from_scipy_sparse_matrix
import warnings
import random # Import the random module here

# Suppress warnings from torch_geometric or other libraries if necessary
warnings.filterwarnings('ignore')

# Set reproducibility
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed) # This line will now work
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Determine device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# # Step 2: Graph Creation and GAT Node Embedding (Improved)


# 1. Load Processed and Balanced Dataset

# Load the output from the improved Step 1
try:
    df_processed_balanced = pd.read_csv("processed_balanced_data.csv")
    print("✅ Loaded processed and balanced dataset with shape:", df_processed_balanced.shape)
except FileNotFoundError:
    print("Error: processed_balanced_data.csv not found. Please ensure Step 1 was run successfully.")
    exit() # Exit if the required file is not found


target_col = "TenYearCHD"
# Use all columns except the target for graph features
feature_columns_graph = [col for col in df_processed_balanced.columns if col != target_col]

# Extract features
X_graph = df_processed_balanced[feature_columns_graph].values
# Extract target (for potential later use, not needed for graph creation)
y_graph = df_processed_balanced[target_col].values

print(f"Features shape for graph creation: {X_graph.shape}")
print(f"Target shape: {y_graph.shape}")


# 2. Feature Representation for Graph Construction

# The data loaded from 'processed_balanced_data.csv' is already scaled (using RobustScaler).
# For k-NN graph construction based on distance, scaling is important.
# We will use the existing scaled features directly.
X_for_knn = X_graph

print("\nUsing RobustScaled features from Step 1 for KNN graph construction.")


# 3. KNN Graph Construction (Optimized)

# Building a k-NN graph where each node represents a patient.
# Edges connect patients who are "similar" in the feature space.
# 'mode='connectivity'' creates a binary adjacency matrix (1 if connected, 0 otherwise).
# 'include_self=False' ensures no self-loops (a patient isn't connected to themselves).
# Choosing 'n_neighbors' is a hyperparameter. More neighbors mean a denser graph.
n_neighbors = 10 # Increased neighbors might provide richer local information

print(f"\nBuilding KNN graph with n_neighbors={n_neighbors}...")
# Using the pre-scaled data X_for_knn
knn_graph = kneighbors_graph(X_for_knn, n_neighbors=n_neighbors, mode='connectivity', include_self=False, n_jobs=-1) # Use all cores

# Convert the sparse graph matrix to COOrdinate format
A_coo = coo_matrix(knn_graph)

# Convert sparse adjacency matrix to PyTorch Geometric format
# edge_index: [2, num_edges] - Stores the indices of connected nodes.
# edge_attr: [num_edges] - Could store edge weights, but 'connectivity' mode results in binary edges, so we might discard edge_attr or keep it as 1s.
# Keeping edge_attr as 1s implicitly indicates connection strength.
edge_index, edge_weight = from_scipy_sparse_matrix(A_coo)
# edge_weight will be all 1s if mode='connectivity'. If mode='distance', it would be distances.
# For GATConv, edge_attr is often not used unless you want weighted attention based on edges.
# Let's pass None for edge_attr initially unless we have meaningful edge weights.
# edge_index, _ = from_scipy_sparse_matrix(A_coo) # Discard edge_weight (all ones)


# Create the graph data object for PyTorch Geometric
# x: Node features [num_nodes, num_features]
# edge_index: Graph connectivity [2, num_edges]
data = Data(
    x=torch.tensor(X_graph, dtype=torch.float), # Use the original features (after scaling)
    edge_index=edge_index
    # Optional: edge_attr=torch.tensor(edge_weight, dtype=torch.float) if using edge weights in GAT
)

print(f"\n✅ Graph data object created with {data.num_nodes} nodes and {data.num_edges} edges.")
# Check if graph is connected (optional but good for dense graphs)
# from torch_geometric.utils import is_connected
# print(f"Is graph connected? {is_connected(data.edge_index, data.num_nodes)}")



# 4. Define Optimized GAT Model

class OptimizedGAT(nn.Module):
    """
    Graph Attention Network (GAT) model to learn node embeddings.
    Increased hidden dimensions, more layers, and Batch Normalization.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.3): # Increased dropout
        super(OptimizedGAT, self).__init__()
        self.dropout = dropout # Store dropout rate

        # GAT Layer 1
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_channels * heads) # Batch Norm after first conv output

        # GAT Layer 2
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads//2, dropout=dropout) # Reduced heads in later layers
        self.bn2 = nn.BatchNorm1d(hidden_channels * (heads//2)) # Batch Norm

        # GAT Layer 3 (Optional - Added for deeper processing)
        self.conv3 = GATConv(hidden_channels * (heads//2), hidden_channels, heads=heads//4 if heads > 4 else 1, dropout=dropout) # More layers
        self.bn3 = nn.BatchNorm1d(hidden_channels * (heads//4 if heads > 4 else 1)) # Batch Norm

        # GAT Layer 4 (Final layer to output_channels)
        # concat=False ensures the output dimension is just out_channels, not out_channels * heads
        self.conv4 = GATConv(hidden_channels * (heads//4 if heads > 4 else 1), out_channels, heads=1, concat=False, dropout=dropout)


    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        # edge_attr is None by default if not passed to Data object, which is fine for standard GATConv

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training) # Apply dropout to input features
        x = self.conv1(x, edge_index) # No edge_attr used by default GATConv
        x = self.bn1(x) # Apply Batch Norm
        x = F.elu(x) # Apply activation

        # Layer 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)

        # Layer 3
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.elu(x)

        # Layer 4 (Output Layer)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv4(x, edge_index) # Final layer output without activation here

        return x

# Instantiate Optimized GAT model
# in_channels: number of features per node (same as number of columns in X_graph)
# hidden_channels: dimension of hidden representations before attention aggregation
# out_channels: final dimension of the learned node embeddings
gat_in_channels = X_graph.shape[1]
gat_hidden_channels = 64 # Reduced hidden channels slightly but added more layers
gat_out_channels = 64  # Increased output embedding dimension

model_gat = OptimizedGAT(in_channels=gat_in_channels,
                         hidden_channels=gat_hidden_channels,
                         out_channels=gat_out_channels,
                         heads=8, # Keep heads
                         dropout=0.3).to(device) # Move model to device
print("\n✅ Optimized GAT Model Defined:", model_gat)


# 5. Forward Pass to Generate Node Embeddings

print("\n--- Generating Node Embeddings using GAT ---")
model_gat.eval() # Set model to evaluation mode
with torch.no_grad(): # Disable gradient calculations
    # Move graph data to the same device as the model
    data = data.to(device)
    node_embeddings = model_gat(data)

print(f"\n✅ Generated Node Embeddings with shape: {node_embeddings.shape}")
# Expected shape: (number of nodes/samples, gat_out_channels) -> (df_processed_balanced.shape[0], 64)


# Save the node embeddings to a file
# These embeddings represent the graph-aware features for each patient/node.
np.save('gat_node_embeddings.npy', node_embeddings.cpu().numpy())
print("✅ Saved GAT node embeddings to 'gat_node_embeddings.npy'")



# 6. Visualize Node Embeddings (T-SNE)

print("\n--- Visualizing Node Embeddings (T-SNE) ---")
# Ensure embeddings are on CPU and as NumPy array for t-SNE
embeddings_np = node_embeddings.cpu().numpy()

# Use a subset for t-SNE if the dataset is very large, as it's computationally intensive
tsne_samples = min(embeddings_np.shape[0], 2000) # Limit samples for faster plotting
if embeddings_np.shape[0] > tsne_samples:
    print(f"Warning: Using a subset of {tsne_samples} samples for t-SNE visualization due to large dataset size.")
    # Randomly sample indices
    sample_indices = np.random.choice(embeddings_np.shape[0], tsne_samples, replace=False)
    embeddings_subset = embeddings_np[sample_indices]
    targets_subset = y_graph[sample_indices] # Get corresponding targets for coloring
else:
    embeddings_subset = embeddings_np
    targets_subset = y_graph


tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init='pca', learning_rate='auto') # Added init='pca' and learning_rate='auto'
embeddings_2d = tsne.fit_transform(embeddings_subset)


plt.figure(figsize=(8, 6))
# Scatter plot, coloring points by their original target variable (CHD status)
# This helps visualize if the embeddings are separating the classes
scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=targets_subset, cmap='coolwarm', alpha=0.7) # Use targets_subset for coloring
plt.title("T-SNE Projection of GAT Node Embeddings (Colored by TenYearCHD)")
plt.xlabel("T-SNE Dimension 1")
plt.ylabel("T-SNE Dimension 2")
# Add a legend for the colors
legend_labels = ['No CHD (0)', 'CHD (1)']
legend = plt.legend(*scatter.legend_elements(), title="TenYearCHD", loc="best")
legend.get_texts()[0].set_text(legend_labels[0]) # Correct label for 0
legend.get_texts()[1].set_text(legend_labels[1]) # Correct label for 1

plt.show()


print("\n✅ Step 2: Graph Creation and GAT Node Embedding Complete!")
