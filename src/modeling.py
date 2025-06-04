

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

 
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")



try:
    df_processed_balanced = pd.read_csv("processed_balanced_data.csv")
    print(" Loaded processed and balanced dataset with shape:", df_processed_balanced.shape)
except FileNotFoundError:
    print("Error: processed_balanced_data.csv not found. Please ensure Step 1 was run successfully.")
    exit() 


target_col = "TenYearCHD"

feature_columns_temporal = [col for col in df_processed_balanced.columns if col != target_col]


X_temporal_features = df_processed_balanced[feature_columns_temporal].values

y_temporal = df_processed_balanced[target_col].values

print(f"Features shape for temporal sequence creation: {X_temporal_features.shape}")
print(f"Target shape: {y_temporal.shape}")


window_size = 5 

temporal_sequences_list = []

if len(X_temporal_features) >= window_size:
    temporal_sequences_list = [X_temporal_features[i:i+window_size] for i in range(len(X_temporal_features) - window_size + 1)]

if not temporal_sequences_list:
    print("Error: Not enough samples in the data to create temporal sequences with window size", window_size)
    exit() 

temporal_sequences_np = np.array(temporal_sequences_list)

print(f"\n Created temporal sequences with shape: {temporal_sequences_np.shape}")

num_temporal_samples = temporal_sequences_np.shape[0]
X_aligned = X_temporal_features[:num_temporal_samples] 
y_aligned = y_temporal[:num_temporal_samples] 



print(f"Aligned original features shape (for graph branch): {X_aligned.shape}")
print(f"Aligned targets shape: {y_aligned.shape}")


temporal_sequences_tensor = torch.tensor(temporal_sequences_np, dtype=torch.float)
aligned_features_tensor = torch.tensor(X_aligned, dtype=torch.float)
aligned_targets_tensor = torch.tensor(y_aligned, dtype=torch.float) 

temp_dataset = TensorDataset(temporal_sequences_tensor)
batch_size = 64 
dataloader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False) 

class PositionalEncoding(nn.Module):
    """Adds learned positional encoding to input sequences."""
    def __init__(self, feature_dim, seq_len):
        super(PositionalEncoding, self).__init__()
        
        self.encoding = nn.Parameter(torch.randn(1, seq_len, feature_dim))

    def forward(self, x):
        
        return x + self.encoding.expand(x.size(0), -1, -1)


class ScaledDotProductAttention(nn.Module):
    """Computes scaled dot-product attention over the time dimension of LSTM output."""
    def __init__(self, feature_dim): 
        super(ScaledDotProductAttention, self).__init__()
        self.scale_factor = torch.sqrt(torch.tensor(feature_dim, dtype=torch.float))

    def forward(self, lstm_out):
       
        scores = torch.matmul(lstm_out, lstm_out.transpose(1, 2)) / self.scale_factor.to(lstm_out.device) 

       

      

        attn_weights = F.softmax(scores, dim=-1) 
      
        weighted_output = torch.matmul(attn_weights, lstm_out)

        aggregated_representation = torch.sum(weighted_output, dim=1)

        return aggregated_representation


class BayesianDropout(nn.Module):
    """Applies dropout during inference for uncertainty estimation (if model.training=True)."""
    def __init__(self, dropout_prob):
        super(BayesianDropout, self).__init__()
        self.dropout_prob = dropout_prob

    def forward(self, x):
       
        return F.dropout(x, p=self.dropout_prob, training=self.training)



class TimeAttentionBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=3, seq_len=5, dropout=0.4): # Increased dropout
        super(TimeAttentionBiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.positional_encoding = PositionalEncoding(input_dim, seq_len)


        lstm_dropout = dropout if num_layers > 1 else 0
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=lstm_dropout)

    
        self.lstm_norm = nn.LayerNorm(hidden_dim * 2)

        self.attention = ScaledDotProductAttention(hidden_dim * 2)

        self.dropout = BayesianDropout(dropout) 

    def forward(self, x):
       
        if x.size(1) != self.seq_len:
             raise ValueError(f"Input sequence length mismatch. Expected {self.seq_len}, got {x.size(1)}")

        x = self.positional_encoding(x)  

     
        lstm_out, _ = self.bilstm(x)  
       
        lstm_out = self.lstm_norm(lstm_out)
       
        weighted_representation = self.attention(lstm_out)  
       
        weighted_representation = self.dropout(weighted_representation)


        return weighted_representation

temporal_input_dim = X_temporal_features.shape[1] 
temporal_hidden_dim = 128 
temporal_num_layers = 3
window_size = 5 

model_time = TimeAttentionBiLSTM(input_dim=temporal_input_dim,
                                 hidden_dim=temporal_hidden_dim,
                                 num_layers=temporal_num_layers,
                                 seq_len=window_size,
                                 dropout=0.4).to(device) 
print("\n Initialized Optimized TimeAttentionBiLSTM:", model_time)



print("\nProcessing sequences to generate temporal representations ")
model_time.eval() 
all_temporal_aggregated_repr = [] 

with torch.no_grad(): 
    for batch in dataloader:
        batch_seq = batch[0].to(device) 
        weighted_repr = model_time(batch_seq) 
        all_temporal_aggregated_repr.append(weighted_repr.cpu().numpy()) 


all_temporal_representations_aggregated = np.concatenate(all_temporal_aggregated_repr, axis=0)

print(f"\n Generated Temporal Aggregated Representations with shape: {all_temporal_representations_aggregated.shape}")



output_filename = "temporal_aggregated_repr.npy"
np.save(output_filename, all_temporal_representations_aggregated)
print(f" Saved Temporal Aggregated Representations to '{output_filename}'")


np.save('aligned_features.npy', X_aligned) 
np.save('aligned_targets.npy', y_aligned) 
print(" Saved aligned features to 'aligned_features.npy'")
print(" Saved aligned targets to 'aligned_targets.npy'")


print("\nVisualizing temporal representation influence (using a processed sample)...")

if all_temporal_representations_aggregated.shape[0] > 0:
    plt.figure(figsize=(8, 4))
    
    plt.plot(all_temporal_representations_aggregated[0], marker="o", linestyle="-", markersize=4)
    plt.title("Temporal Representation Magnitude (First Sample), fontsize=14")
    plt.xlabel("Feature Dimension, fontsize=12")
    plt.ylabel("Magnitude, fontsize=12")
    plt.grid(True)
    plt.show()
else:
    print("No temporal representations generated to visualize.")

