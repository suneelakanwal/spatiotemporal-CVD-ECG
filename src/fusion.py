

try:
    
    node_embeddings_np = np.load('gat_node_embeddings.npy')
    print(f" Loaded GAT node embeddings with shape: {node_embeddings_np.shape}")

   
    temporal_aggregated_repr_np = np.load('temporal_aggregated_repr.npy')
    print(f" Loaded Temporal aggregated representations with shape: {temporal_aggregated_repr_np.shape}")

 
    aligned_features_np = np.load('aligned_features.npy') 
    aligned_targets_np = np.load('aligned_targets.npy')   

    print(f" Loaded aligned features with shape: {aligned_features_np.shape}")
    print(f" Loaded aligned targets with shape: {aligned_targets_np.shape}")


except FileNotFoundError as e:
    print(f"Error loading required data files: {e}.")
   
    exit()
except Exception as e:
    print(f"An unexpected error occurred while loading data: {e}")
    exit()


node_embeddings_tensor = torch.tensor(node_embeddings_np, dtype=torch.float).to(device)
temporal_aggregated_repr_tensor = torch.tensor(temporal_aggregated_repr_np, dtype=torch.float).to(device)



if node_embeddings_tensor.shape[0] != temporal_aggregated_repr_tensor.shape[0]:
    print(f"Warning: Sample count mismatch between GAT embeddings ({node_embeddings_tensor.shape[0]}) and Temporal representations ({temporal_aggregated_repr_tensor.shape[0]}).")
    print("Attempting to align by truncating/selecting based on aligned_features.npy sample count.")
   
    num_samples_aligned = aligned_features_np.shape[0]
    print(f"Aligning to {num_samples_aligned} samples based on aligned_features.npy")

   
    
    if node_embeddings_tensor.shape[0] >= num_samples_aligned:
        node_embeddings_tensor = node_embeddings_tensor[:num_samples_aligned]
        temporal_aggregated_repr_tensor = temporal_aggregated_repr_tensor[:num_samples_aligned] 
        print(f"Aligned GAT embeddings shape: {node_embeddings_tensor.shape}")
        print(f"Aligned Temporal representations shape: {temporal_aggregated_repr_tensor.shape}")
    else:
         print("Error: Cannot align - aligned_features.npy has more samples than GAT embeddings.")
         exit()


print(f"Final aligned sample count for fusion: {node_embeddings_tensor.shape[0]}")



class AdaptiveFeatureFusion(nn.Module):
    """Adaptive Feature Fusion integrating Graph & Temporal Features with increased capacity and residual connections"""
    def __init__(self, graph_dim, temporal_dim, fusion_output_dim=128): 
        super(AdaptiveFeatureFusion, self).__init__()

       
        self.graph_gate = nn.Sequential(
            nn.Linear(graph_dim, graph_dim),
            nn.Sigmoid()
        )
        self.temporal_gate = nn.Sequential(
            nn.Linear(temporal_dim, temporal_dim),
            nn.Sigmoid()
        )

       
        self.fusion_layer1 = nn.Linear(graph_dim + temporal_dim, fusion_output_dim * 2)
        self.bn1 = nn.BatchNorm1d(fusion_output_dim * 2)
        self.fusion_layer2 = nn.Linear(fusion_output_dim * 2, fusion_output_dim)
        self.bn2 = nn.BatchNorm1d(fusion_output_dim)
       
        self.fusion_layer3 = nn.Linear(fusion_output_dim, fusion_output_dim)
        self.bn3 = nn.BatchNorm1d(fusion_output_dim)

        
        self.residual_proj = nn.Linear(graph_dim + temporal_dim, fusion_output_dim) if graph_dim + temporal_dim != fusion_output_dim else nn.Identity()


    def forward(self, graph_batch, temporal_batch):
        
        graph_batch = graph_batch.float()
        temporal_batch = temporal_batch.float()

        weighted_graph = self.graph_gate(graph_batch) * graph_batch
        weighted_temporal = self.temporal_gate(temporal_batch) * temporal_batch

        fused_features_initial = torch.cat((weighted_graph, weighted_temporal), dim=1)

    
        residual = self.residual_proj(fused_features_initial)

        fused_output = F.relu(self.bn1(self.fusion_layer1(fused_features_initial)))
        fused_output = F.relu(self.bn2(self.fusion_layer2(fused_output)))
        fused_output = self.fusion_layer3(fused_output) 
       
        fused_output = F.relu(self.bn3(fused_output + residual)) 
        return fused_output




print("\n Performing Feature Fusion ")

graph_dim = node_embeddings_tensor.shape[1]
temporal_dim = temporal_aggregated_repr_tensor.shape[1]
fusion_output_dim = 128 

fusion_model = AdaptiveFeatureFusion(graph_dim=graph_dim,
                                     temporal_dim=temporal_dim,
                                     fusion_output_dim=fusion_output_dim).to(device)

print("\n Fusion Model Defined:", fusion_model)


fusion_model.eval() 
with torch.no_grad(): 
    fused_representations = fusion_model(node_embeddings_tensor, temporal_aggregated_repr_tensor)

print(f"\n Generated Fused Representations with shape: {fused_representations.shape}")

output_filename = "fused_representations.npy"
np.save(output_filename, fused_representations.cpu().numpy())
print(f" Saved Fused Representations to '{output_filename}'")



print("\n Visualizing Fused Representations (T-SNE) ")


fused_repr_np = fused_representations.cpu().numpy()


aligned_targets_np = aligned_targets_np 

tsne_samples = min(fused_repr_np.shape[0], 2000)
if fused_repr_np.shape[0] > tsne_samples:
    print(f"Warning: Using a subset of {tsne_samples} samples for t-SNE visualization.")
    sample_indices = np.random.choice(fused_repr_np.shape[0], tsne_samples, replace=False)
    fused_repr_subset = fused_repr_np[sample_indices]
    targets_subset = aligned_targets_np[sample_indices] 
else:
    fused_repr_subset = fused_repr_np
    targets_subset = aligned_targets_np


tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init='pca', learning_rate='auto')
fused_repr_2d = tsne.fit_transform(fused_repr_subset)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(fused_repr_2d[:, 0], fused_repr_2d[:, 1], c=targets_subset, cmap='coolwarm', alpha=0.7) 
plt.title(" Projection of Fused Graph+Temporal Representations (Colored by TenYearCHD), fontsize=14")
plt.xlabel("T-SNE Dimension 1, fontsize=12")
plt.ylabel("T-SNE Dimension 2, fontsize=12")

legend_labels = ['No CHD (0)', 'CHD (1)']
legend = plt.legend(*scatter.legend_elements(), title="TenYearCHD", loc="best")

unique_targets_subset = np.unique(targets_subset)
if 0 in unique_targets_subset and 1 in unique_targets_subset:
    legend.get_texts()[0].set_text(legend_labels[0]) 
    legend.get_texts()[1].set_text(legend_labels[1]) 
elif 0 in unique_targets_subset:
     legend.get_texts()[0].set_text(legend_labels[0]) 
else: 
     legend.get_texts()[0].set_text(legend_labels[1]) 


plt.show()

