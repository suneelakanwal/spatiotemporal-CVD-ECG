

class FinalBiLSTMPredictor(nn.Module):
   
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, dropout=0.3, output_dim=1):
        super(FinalBiLSTMPredictor, self).__init__()

        self.bilstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.norm = nn.LayerNorm(hidden_dim * 2)

        self.attention_layer = nn.Linear(hidden_dim * 2, 1)

        self.dropout = nn.Dropout(dropout)

        self.linear = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        assert len(x.shape) == 3, f"Expected (batch_size, seq_length, input_dim), got {x.shape}"

        lstm_out, _ = self.bilstm(x)  
        lstm_out = self.dropout(lstm_out)

        lstm_out = self.norm(lstm_out)

        attention_scores = self.attention_layer(lstm_out) 
        attention_weights = F.softmax(attention_scores, dim=1)  

        weighted_output = torch.sum(lstm_out * attention_weights, dim=1)  

        prediction = self.linear(weighted_output)

        return prediction, lstm_out

batch_size_final = 32
seq_length_final = 5
fusion_output_dim = 64

fused_sequence = torch.randn(batch_size_final, seq_length_final, fusion_output_dim)

final_bilstm_model = FinalBiLSTMPredictor(
    input_dim=fusion_output_dim,
    hidden_dim=64,  
    num_layers=1,
    dropout=0.3,  
    output_dim=1
)

final_bilstm_model.eval()
with torch.no_grad():
    final_prediction, final_lstm_out = final_bilstm_model(fused_sequence)

#  Print Shapes 
print("\nOptimized Final Bi-LSTM Model Summary:")
print(final_bilstm_model)

print("\nFinal prediction shape:", final_prediction.shape)  
print("Final LSTM output shape:", final_lstm_out.shape)    

