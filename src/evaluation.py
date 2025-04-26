
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

class WeightedFocalBCEHybridLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=1.5, bce_weight=0.3):
        super(WeightedFocalBCEHybridLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        epsilon = 1e-7
        probs = torch.sigmoid(logits)
        targets = targets.float()
    
        pos_weight = (targets.sum() / targets.shape[0]).item()
        neg_weight = 1 - pos_weight
        
        focal_loss = -self.alpha * (1 - probs) ** self.gamma * targets * torch.log(probs + epsilon) * pos_weight \
                     - (1 - self.alpha) * probs ** self.gamma * (1 - targets) * torch.log(1 - probs + epsilon) * neg_weight
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets)
        return (1 - self.bce_weight) * focal_loss.mean() + self.bce_weight * bce_loss


class AttentionFeatureFusion(nn.Module):
    
    def __init__(self, graph_dim, temporal_dim, common_dim=256, fusion_output_dim=512):
        super(AttentionFeatureFusion, self).__init__()
        self.graph_proj = nn.Linear(graph_dim, common_dim)
        self.temporal_proj = nn.Linear(temporal_dim, common_dim)
     
        self.attention_layer = nn.MultiheadAttention(embed_dim=common_dim, num_heads=4, dropout=0.1)
        self.fusion_layer = nn.Linear(common_dim, fusion_output_dim)
    
    def forward(self, graph_batch, temporal_batch):
     
        g_proj = self.graph_proj(graph_batch)    
        t_proj = self.temporal_proj(temporal_batch) 
      
        fused_seq = torch.stack([g_proj, t_proj], dim=1)
      
        fused_seq = fused_seq.permute(1, 0, 2)
        attn_out, _ = self.attention_layer(fused_seq, fused_seq, fused_seq)
      
        attn_out = attn_out.permute(1, 0, 2)
        fused = attn_out.mean(dim=1)  
        fused_features = F.relu(self.fusion_layer(fused)) 
        return fused_features

class FinalPipelineModel(nn.Module):
    
    def __init__(self, graph_input_dim, temporal_input_dim, temporal_hidden_dim, 
                 temporal_num_layers, final_hidden_dim, final_output_dim=1):
        super(FinalPipelineModel, self).__init__()
  
        self.graph_branch = nn.Sequential(
            nn.Linear(graph_input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )
      
        self.temporal_branch = nn.LSTM(
            temporal_input_dim,
            temporal_hidden_dim,
            num_layers=temporal_num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.1
        )
        self.temporal_norm = nn.LayerNorm(temporal_hidden_dim * 2)
      
        self.feature_fusion = AttentionFeatureFusion(
            graph_dim=256,
            temporal_dim=temporal_hidden_dim * 2,
            common_dim=256,
            fusion_output_dim=512
        )
    
        self.extra_dense = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
        self.final_bilstm = nn.LSTM(256, final_hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(final_hidden_dim, final_output_dim)
    
    def forward(self, graph_data, temporal_seq):
      
        graph_embed = self.graph_branch(graph_data)       
        temporal_out, _ = self.temporal_branch(temporal_seq)   
        temporal_out = self.temporal_norm(temporal_out)        
        temporal_feat = temporal_out[:, -1, :]               
        fused_features = self.feature_fusion(graph_embed, temporal_feat)  
        refined_features = self.extra_dense(fused_features)  
        fused_seq = refined_features.unsqueeze(1)            
        lstm_out, _ = self.final_bilstm(fused_seq)             
        prediction = self.output_layer(lstm_out[:, -1, :])     
        return prediction

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv("framingham.csv")
num_cols = df.select_dtypes(include=np.number).columns.tolist()
df[num_cols] = SimpleImputer(strategy="median").fit_transform(df[num_cols])
features = df.drop(columns=["TenYearCHD"]).values
targets = df["TenYearCHD"].values

X_resampled, y_resampled = SMOTE().fit_resample(features, targets)
graph_data_tensor = torch.tensor(X_resampled, dtype=torch.float)
targets_tensor = torch.tensor(y_resampled, dtype=torch.float)

window_size = 5
temporal_sequences = [X_resampled[i:i+window_size] for i in range(len(X_resampled) - window_size + 1)]
temporal_sequences_tensor = torch.tensor(np.array(temporal_sequences), dtype=torch.float)

valid_size = min(graph_data_tensor.shape[0], temporal_sequences_tensor.shape[0], targets_tensor.shape[0])
graph_data_tensor = graph_data_tensor[:valid_size]
temporal_sequences_tensor = temporal_sequences_tensor[:valid_size]
targets_tensor = targets_tensor[:valid_size]

dataset = TensorDataset(graph_data_tensor, temporal_sequences_tensor, targets_tensor)
train_size = int(0.7 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
batch_size = 128
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = FinalPipelineModel(
    graph_input_dim=15,          
    temporal_input_dim=15,        
    temporal_hidden_dim=256,     
    temporal_num_layers=2,
    final_hidden_dim=256,
    final_output_dim=1
).to(device)

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = WeightedFocalBCEHybridLoss(alpha=0.85, gamma=1.5, bce_weight=0.3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True)

num_epochs = 100

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    for graph_data, temporal_seq, targets in train_loader:
        graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(graph_data, temporal_seq)
        loss = criterion(outputs.squeeze(), targets.squeeze())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        optimizer.step()
        epoch_loss += loss.item()
    
    model.eval()
    all_targets, all_preds = [], []
    with torch.no_grad():
        for graph_data, temporal_seq, targets in val_loader:
            graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)
            outputs = model(graph_data, temporal_seq)
            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(outputs.cpu().numpy())
    
    all_targets = np.array(all_targets)
    all_preds_logits = np.array(all_preds)
    all_preds_probs = torch.sigmoid(torch.tensor(all_preds_logits)).numpy()
 
    fpr, tpr, thresholds = roc_curve(all_targets, all_preds_probs)
    j_scores = tpr - fpr
    best_index = np.argmax(j_scores)
    best_thresh = thresholds[best_index]
    
    final_preds = (all_preds_probs >= best_thresh).astype(int)
    val_auc = roc_auc_score(all_targets, all_preds_probs)
    val_accuracy = accuracy_score(all_targets, final_preds)
    val_f1 = f1_score(all_targets, final_preds)
    
    print(f"Epoch {epoch}: Loss = {epoch_loss/len(train_loader):.4f}, Val AUC = {val_auc:.4f}, Accuracy = {val_accuracy:.4f}, F1 Score = {val_f1:.4f}, Best Threshold = {best_thresh:.2f}")
    scheduler.step(val_auc)


original_dataset = train_dataset.dataset if isinstance(train_dataset, torch.utils.data.Subset) else train_dataset


graph_data_tensor = original_dataset.tensors[0] 


pca = PCA(n_components=15)  
compressed_graph_data = pca.fit_transform(graph_data_tensor.numpy()) 

best_lr, best_g_out, best_t_hdim, best_t_layers, best_f_out, best_f_hdim = 0.00002, 64, 512, 3, 512, 128 

class AttentionLayer(nn.Module):
    def __init__(self, input_dim):
        super(AttentionLayer, self).__init__()
        self.attention_weights = nn.Linear(input_dim, 1)

    def forward(self, x):
        attn_scores = torch.sigmoid(self.attention_weights(x))
        return x * attn_scores

class EnhancedModel(nn.Module):
    def __init__(self, graph_input_dim, graph_out_dim, temporal_input_dim, temporal_hidden_dim,
                 temporal_num_layers, fusion_output_dim, final_hidden_dim, final_output_dim=1):
        super(EnhancedModel, self).__init__()
        self.graph_branch = nn.Sequential(
            nn.Linear(graph_input_dim, graph_out_dim),
            nn.BatchNorm1d(graph_out_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.temporal_branch = nn.LSTM(temporal_input_dim, temporal_hidden_dim, num_layers=temporal_num_layers, bidirectional=True, batch_first=True)
        self.attention_layer = AttentionLayer(temporal_hidden_dim * 2)
        self.fusion_layer = nn.Linear(graph_out_dim + (temporal_hidden_dim * 2), fusion_output_dim)
        self.final_bilstm = nn.LSTM(fusion_output_dim, final_hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(final_hidden_dim, final_output_dim)

    def forward(self, graph_data, temporal_seq):
        graph_embedding = self.graph_branch(graph_data)
        temporal_output, _ = self.temporal_branch(temporal_seq)
        attended_temporal_output = self.attention_layer(temporal_output[:, -1, :])
        fused = torch.cat((graph_embedding, attended_temporal_output), dim=1)
        fused_features = self.fusion_layer(fused).unsqueeze(1)
        lstm_out, _ = self.final_bilstm(fused_features)
        prediction = self.output_layer(lstm_out[:, -1, :])
        return prediction

final_model = EnhancedModel(15, best_g_out, 15, best_t_hdim, best_t_layers, best_f_out, best_f_hdim, 1).to(device)

optimizer = optim.Adam(final_model.parameters(), lr=best_lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5) 

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.5]).to(device)) 

num_epochs = 50  
train_losses = []
val_losses = []

print("\nStarting final model training...")

early_stopping_patience = 20
best_val_auc = 0.0
epochs_no_improve = 0

for epoch in range(num_epochs):
    final_model.train()
    running_loss = 0
    for graph_data, temporal_seq, targets in train_loader:
        graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = final_model(graph_data, temporal_seq)
        loss = criterion(outputs.squeeze(), targets.squeeze())
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_losses.append(running_loss / len(train_loader))

    final_model.eval()
    val_loss = 0
    all_targets = []
    all_preds = []
    with torch.no_grad():
        for graph_data, temporal_seq, targets in val_loader:
            graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)
            outputs = final_model(graph_data, temporal_seq)
            loss = criterion(outputs.squeeze(), targets.squeeze())
            val_loss += loss.item()

            all_targets.append(targets.cpu().numpy())
            all_preds.append(outputs.cpu().numpy())

    val_losses.append(val_loss / len(val_loader))

    all_targets = np.concatenate(all_targets).flatten()
    all_preds = np.concatenate(all_preds).flatten()
    all_preds_probs = torch.sigmoid(torch.tensor(all_preds)).numpy().flatten()
    all_targets = np.where(all_targets >= 0.5, 1, 0).astype(int)

    val_auc = roc_auc_score(all_targets, all_preds_probs)
    print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Val AUC: {val_auc:.4f}")

    scheduler.step(val_auc)

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= early_stopping_patience:
            print("\nEarly stopping triggered due to no validation improvement.")
            break

print("\nFinal model training complete!")



