# Graph Learning & Attention Graph Convolutional Network (AGCN)

feature_columns = [col for col in df_processed.columns if col not in ['TenYearCHD', 'age_raw', 'time_step']]
print("Feature columns used for graph construction:", feature_columns)


if df_processed[feature_columns].isnull().sum().sum() > 0:
    print("Warning: Missing values found in feature columns. Dropping rows with NaN values.")
    df_processed = df_processed.dropna(subset=feature_columns)


X_graph = df_processed[feature_columns].values


knn_graph = kneighbors_graph(X_graph, n_neighbors=5, mode='distance', include_self=False)  #  Adjusted neighbor count
A_coo = coo_matrix(knn_graph)

edge_index, edge_weight = from_scipy_sparse_matrix(A_coo)

data = Data(
    x=torch.tensor(X_graph, dtype=torch.float),
    edge_index=edge_index,
    edge_attr=torch.tensor(edge_weight, dtype=torch.float).clone().detach()
)

print("\nGraph data object created with {} nodes and {} edges.".format(data.num_nodes, data.num_edges))


class OptimizedAGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4, dropout=0.3):
        super(OptimizedAGCN, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_channels * heads) 
        self.gat2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout)
        self.norm2 = nn.LayerNorm(out_channels)

    def forward(self, data):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr
        x = self.gat1(x, edge_index, edge_weight)
        x = F.elu(self.norm1(x))  
        x = self.gat2(x, edge_index, edge_weight)
        return self.norm2(x)


model = OptimizedAGCN(in_channels=len(feature_columns), hidden_channels=64, out_channels=16, heads=4, dropout=0.3)

print("\nAGCN model summary:")
print(model)

model.eval()
with torch.no_grad():
    node_embeddings = model(data)

print("\nOptimized Node embeddings shape:", node_embeddings.shape)  

embeddings_np = node_embeddings.cpu().numpy()
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings_np)

#Time Attention + Bi-LSTM for Temporal Dependencies

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np

class TimeAttentionBiLSTM(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, num_layers=3, dropout=0.2):
        
        super(TimeAttentionBiLSTM, self).__init__()
        self.hidden_dim = hidden_dim

        self.bilstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0  
        )

        self.dropout = nn.Dropout(dropout)

        self.norm_layer = nn.LayerNorm(hidden_dim * 2)
       
        self.attention_layer = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        
        lstm_out, _ = self.bilstm(x)  

       
        lstm_out = self.dropout(lstm_out)

        lstm_out = self.norm_layer(lstm_out)

        attention_scores = self.attention_layer(lstm_out)  

        attention_weights = F.softmax(attention_scores, dim=1)  

        weighted_representation = torch.sum(lstm_out * attention_weights, dim=1)  

        return weighted_representation, attention_weights



sequences_tensor = torch.tensor(sequences, dtype=torch.float)

assert sequences_tensor.shape[2] == 15, f"Expected 15 features, but got {sequences_tensor.shape[2]}. Check Step 1."

sequences_tensor = sequences_tensor[~torch.isnan(sequences_tensor).any(dim=(1, 2))]

batch_size = 32
dataset = TensorDataset(sequences_tensor)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

input_dim = sequences_tensor.shape[2]   
hidden_dim = 64                           
num_layers = 3                            
dropout = 0.3                            


model_time = TimeAttentionBiLSTM(input_dim, hidden_dim, num_layers, dropout)
print("Initialized TimeAttentionBiLSTM with parameters:")
print(model_time)

model_time.eval()  
with torch.no_grad():
    for batch in dataloader:
        batch_seq = batch[0]  
        weighted_repr, attn_weights = model_time(batch_seq)
        print("Batch sequence shape:", batch_seq.shape)              
        print("Weighted representation shape:", weighted_repr.shape)  
        print("Attention weights shape:", attn_weights.shape)         
        sample_attn = attn_weights[0].squeeze(-1).cpu().numpy()       
        print("Attention weights for the first sample in batch:", sample_attn)
        break 




