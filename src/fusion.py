

class FeatureFusion(nn.Module):
   
    def __init__(self, graph_dim, temporal_dim, fusion_output_dim=64):
        super(FeatureFusion, self).__init__()

        self.graph_weight = nn.Parameter(torch.ones(1))
        self.temporal_weight = nn.Parameter(torch.ones(1))

        self.fusion_layer1 = nn.Linear(graph_dim + temporal_dim, fusion_output_dim * 2)
        self.fusion_layer2 = nn.Linear(fusion_output_dim * 2, fusion_output_dim)

    def forward(self, graph_batch, temporal_batch):
        
        assert graph_batch.shape[0] == temporal_batch.shape[0], "Batch sizes must match for fusion."
        assert graph_batch.shape[1] + temporal_batch.shape[1] == self.fusion_layer1.in_features, "Feature dimensions must align."

        weighted_graph = self.graph_weight * graph_batch
        weighted_temporal = self.temporal_weight * temporal_batch

        fused_features = torch.cat((weighted_graph, weighted_temporal), dim=1)

        fused_output = F.elu(self.fusion_layer1(fused_features)) 
        fused_output = F.elu(self.fusion_layer2(fused_output))  

        return fused_output

node_embeddings = torch.randn(4240, 16)  
weighted_repr   = torch.randn(32, 64)   

batch_size = weighted_repr.shape[0]
graph_batch = node_embeddings[:batch_size]  
temporal_batch = weighted_repr  

graph_dim = 16
temporal_dim = 64
fusion_output_dim = 64

fusion_model = FeatureFusion(graph_dim, temporal_dim, fusion_output_dim)
print("\nFeatureFusion model summary:")
print(fusion_model)

fused_output = fusion_model(graph_batch, temporal_batch)


print("Graph batch shape:", graph_batch.shape)     
print("Temporal batch shape:", temporal_batch.shape)  
print("Fused feature shape before linear transformation:", fused_output.shape)  
