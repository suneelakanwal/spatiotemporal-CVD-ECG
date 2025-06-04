

target_col = "TenYearCHD"

feature_columns_graph = [col for col in df_processed_balanced.columns if col != target_col]


X_graph = df_processed_balanced[feature_columns_graph].values

y_graph = df_processed_balanced[target_col].values

print(f"Features shape for graph creation: {X_graph.shape}")
print(f"Target shape: {y_graph.shape}")


X_for_knn = X_graph

print("\nUsing RobustScaled features from Step 1 for KNN graph construction.")



n_neighbors = 10 

print(f"\nBuilding KNN graph with n_neighbors={n_neighbors}...")

knn_graph = kneighbors_graph(X_for_knn, n_neighbors=n_neighbors, mode='connectivity', include_self=False, n_jobs=-1) 


A_coo = coo_matrix(knn_graph)


edge_index, edge_weight = from_scipy_sparse_matrix(A_coo)

data = Data(
    x=torch.tensor(X_graph, dtype=torch.float),
    edge_index=edge_index
    
)

print(f"\n Graph data object created with {data.num_nodes} nodes and {data.num_edges} edges.")




#  Define Optimized GAT Model

class OptimizedGAT(nn.Module):
    """
    Graph Attention Network (GAT) model to learn node embeddings.
    Increased hidden dimensions, more layers, and Batch Normalization.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8, dropout=0.3): 
        super(OptimizedGAT, self).__init__()
        self.dropout = dropout 

    
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_channels * heads) 

        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads//2, dropout=dropout) 
        self.bn2 = nn.BatchNorm1d(hidden_channels * (heads//2)) 

       
        self.conv3 = GATConv(hidden_channels * (heads//2), hidden_channels, heads=heads//4 if heads > 4 else 1, dropout=dropout) # More layers
        self.bn3 = nn.BatchNorm1d(hidden_channels * (heads//4 if heads > 4 else 1)) # Batch Norm

        self.conv4 = GATConv(hidden_channels * (heads//4 if heads > 4 else 1), out_channels, heads=1, concat=False, dropout=dropout)


    def forward(self, data):
        x, edge_index = data.x, data.edge_index
       
        x = F.dropout(x, p=self.dropout, training=self.training) 
        x = self.conv1(x, edge_index) 
        x = self.bn1(x) 
        x = F.elu(x) 

      
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.elu(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.elu(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv4(x, edge_index) # Final layer output without activation here

        return x


gat_in_channels = X_graph.shape[1]
gat_hidden_channels = 64 
gat_out_channels = 64  

model_gat = OptimizedGAT(in_channels=gat_in_channels,
                         hidden_channels=gat_hidden_channels,
                         out_channels=gat_out_channels,
                         heads=8, 
                         dropout=0.3).to(device) 
print("\n✅ Optimized GAT Model Defined:", model_gat)




print("\n--- Generating Node Embeddings using GAT ---")
model_gat.eval()
with torch.no_grad(): 
    
    data = data.to(device)
    node_embeddings = model_gat(data)

print(f"\n Generated Node Embeddings with shape: {node_embeddings.shape}")


np.save('gat_node_embeddings.npy', node_embeddings.cpu().numpy())
print(" Saved GAT node embeddings to 'gat_node_embeddings.npy'")



print("\n--- Visualizing Node Embeddings (T-SNE) ---")

embeddings_np = node_embeddings.cpu().numpy()

tsne_samples = min(embeddings_np.shape[0], 2000)
if embeddings_np.shape[0] > tsne_samples:
    print(f"Warning: Using a subset of {tsne_samples} samples for t-SNE visualization due to large dataset size.")
  
    sample_indices = np.random.choice(embeddings_np.shape[0], tsne_samples, replace=False)
    embeddings_subset = embeddings_np[sample_indices]
    targets_subset = y_graph[sample_indices] 
else:
    embeddings_subset = embeddings_np
    targets_subset = y_graph


tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init='pca', learning_rate='auto') 
embeddings_2d = tsne.fit_transform(embeddings_subset)


plt.figure(figsize=(8, 6))

scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=targets_subset, cmap='coolwarm', alpha=0.7) # Use targets_subset for coloring
plt.title("T-SNE Projection of GAT Node Embeddings (Colored by TenYearCHD)")
plt.xlabel("T-SNE Dimension 1")
plt.ylabel("T-SNE Dimension 2")

legend_labels = ['No CHD (0)', 'CHD (1)']
legend = plt.legend(*scatter.legend_elements(), title="TenYearCHD", loc="best")
legend.get_texts()[0].set_text(legend_labels[0]) 
legend.get_texts()[1].set_text(legend_labels[1]) 

plt.show()


print("\n Step 2: Graph Creation and GAT Node Embedding Complete!")
