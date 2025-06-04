

try:
    fused_representations_np = np.load('fused_representations.npy')
    print(f" Loaded Fused Representations with shape: {fused_representations_np.shape}")

  
    aligned_targets_np = np.load('aligned_targets.npy')
    print(f" Loaded Aligned Targets with shape: {aligned_targets_np.shape}")

    if fused_representations_np.shape[0] != aligned_targets_np.shape[0]:
        print(f"Error: Sample count mismatch between fused representations ({fused_representations_np.shape[0]}) and aligned targets ({aligned_targets_np.shape[0]}).")
        exit()

except FileNotFoundError as e:
    print(f"Error loading required data files: {e}. Please ensure Step 4 was run successfully.")
    exit()
except Exception as e:
    print(f"An unexpected error occurred while loading data: {e}")
    exit()




class FinalTemporalPredictor(nn.Module):
    """
    Takes fused features, processes them as a sequence of length 1
    using a temporal layer (e.g., Bi-LSTM), and applies a final linear layer.
    """
    def __init__(self, input_dim, temporal_hidden_dim=64, num_temporal_layers=1, dropout_rate=0.3, output_dim=1):
        super(FinalTemporalPredictor, self).__init__()

        self.temporal_layer = nn.LSTM(
            input_dim,
            temporal_hidden_dim,
            num_layers=num_temporal_layers,
            batch_first=True,
            bidirectional=True, 
            dropout=dropout_rate if num_temporal_layers > 1 else 0 
        )
        
        self.temporal_norm = nn.LayerNorm(temporal_hidden_dim * 2) 

       
        self.output_layer = nn.Linear(temporal_hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout_rate) 


    def forward(self, fused_features):
        
        temporal_input = fused_features.unsqueeze(1) 

      
        temporal_out, _ = self.temporal_layer(temporal_input) 
        temporal_out = self.temporal_norm(temporal_out) 
        temporal_feat = temporal_out[:, -1, :] 

     
        temporal_feat = self.dropout(temporal_feat)

      
        prediction = self.output_layer(temporal_feat) 

        return prediction


input_dim = fused_representations_tensor.shape[1] 


temporal_hidden_dim = 64 
num_temporal_layers = 1  
dropout_rate = 0.3       
output_dim = 1           

final_predictor_model = FinalTemporalPredictor(
    input_dim=input_dim,
    temporal_hidden_dim=temporal_hidden_dim,
    num_temporal_layers=num_temporal_layers,
    dropout_rate=dropout_rate,
    output_dim=output_dim
).to(device)

print("\n✅ Final Temporal Predictor Model Defined:", final_predictor_model)


final_predictor_model.eval()
with torch.no_grad(): 
    final_predictions_logits = final_predictor_model(fused_representations_tensor)

print(f"\n✅ Generated final predictions (logits) with shape: {final_predictions_logits.shape}")





