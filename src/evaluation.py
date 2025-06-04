class WeightedFocalBCEHybridLoss(nn.Module):
    """
    Hybrid Loss function combining Weighted Focal Loss and Binary Cross-Entropy.
    More standard implementation with alpha handling class imbalance implicitly in Focal part.
    """
    def __init__(self, alpha=0.75, gamma=2.0, bce_weight=0.5):
        super(WeightedFocalBCEHybridLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        """
        Calculates the hybrid loss.

        Args:
            logits (torch.Tensor): Raw output from the model before sigmoid. Shape [batch_size]
            targets (torch.Tensor): True labels (0 or 1). Shape [batch_size]

        Returns:
            torch.Tensor: The calculated loss for the batch.
        """
        epsilon = 1e-7

        targets = targets.float()
        probs = torch.sigmoid(logits)
        probs = torch.clamp(probs, epsilon, 1.0 - epsilon)

        
        log_probs = torch.log(probs)
        log_1_minus_probs = torch.log(1.0 - probs)
        ce = -targets * log_probs - (1.0 - targets) * log_1_minus_probs
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focusing_factor = (1.0 - pt) ** self.gamma
        alpha_factor = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_loss_per_sample = alpha_factor * focusing_factor * ce
        focal_loss = focal_loss_per_sample.mean()

       
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets)

       
        hybrid_loss = (1.0 - self.bce_weight) * focal_loss + self.bce_weight * bce_loss

        return hybrid_loss



class AttentionFeatureFusion(nn.Module):
    """
    Projects both graph and temporal features into a common space,
    stacks them to form a short sequence, applies multi-head attention,
    and outputs a fused representation. Increased dimensions and added dropout.
    """
    def __init__(self, graph_dim, temporal_dim, common_dim=384, fusion_output_dim=768, dropout_rate=0.3): 
        super(AttentionFeatureFusion, self).__init__()
        self.graph_proj = nn.Sequential(
            nn.Linear(graph_dim, common_dim),
            nn.BatchNorm1d(common_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate) 
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_dim, common_dim),
            nn.BatchNorm1d(common_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate) 
        )
        self.attention_layer = nn.MultiheadAttention(embed_dim=common_dim, num_heads=12, dropout=dropout_rate, batch_first=False) 

        self.fusion_layer = nn.Sequential(
            nn.Linear(common_dim, fusion_output_dim),
            nn.BatchNorm1d(fusion_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate) 
        )


    def forward(self, graph_batch, temporal_batch):
        g_proj = self.graph_proj(graph_batch)
        t_proj = self.temporal_proj(temporal_batch)

        fused_seq = torch.stack([g_proj, t_proj], dim=1)
        fused_seq = fused_seq.permute(1, 0, 2)

        attn_out, _ = self.attention_layer(query=fused_seq, key=fused_seq, value=fused_seq)
        attn_out = attn_out.permute(1, 0, 2)

        fused_aggregated = attn_out.mean(dim=1)
        fused_features = self.fusion_layer(fused_aggregated)

        return fused_features


class FinalPipelineModel(nn.Module):
    """
    Integrates a graph branch and a temporal branch with attention-based fusion,
    then further refines the fused features and uses a final LSTM for classification.
    Increased capacity and dropout. Adjusted architecture slightly.
    """
    def __init__(self, graph_input_dim, temporal_input_dim, temporal_hidden_dim,
                 temporal_num_layers, final_hidden_dim, final_output_dim=1, dropout_rate=0.5): 
        super(FinalPipelineModel, self).__init__()
        self.dropout_rate = dropout_rate

     
        self.graph_branch = nn.Sequential(
            nn.Linear(graph_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate), 
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8) 
        )
   
        self.temporal_branch = nn.LSTM(
            temporal_input_dim,
            temporal_hidden_dim,
            num_layers=temporal_num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate * 0.8 if temporal_num_layers > 1 else 0 
        )
        self.temporal_norm = nn.LayerNorm(temporal_hidden_dim * 2)
        self.temporal_output_dropout = nn.Dropout(dropout_rate * 0.8) 

    
        self.feature_fusion = AttentionFeatureFusion(
            graph_dim=256,
            temporal_dim=temporal_hidden_dim * 2,
            common_dim=384,
            fusion_output_dim=768,
            dropout_rate=dropout_rate * 0.6 
        )

        self.extra_dense = nn.Sequential(
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate), 
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8) 
        )

    
        self.final_bilstm = nn.LSTM(
            256,
            final_hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate * 0.8 
        )
        self.final_norm = nn.LayerNorm(final_hidden_dim * 2)
        self.final_lstm_output_dropout = nn.Dropout(dropout_rate * 0.8) 
                     
        self.output_layer = nn.Linear(final_hidden_dim * 2, final_output_dim)


    def forward(self, graph_data, temporal_seq):
        graph_embed = self.graph_branch(graph_data)

        temporal_out, _ = self.temporal_branch(temporal_seq)
        temporal_out = self.temporal_norm(temporal_out)
        temporal_feat = temporal_out[:, -1, :]
        temporal_feat = self.temporal_output_dropout(temporal_feat)

        fused_features = self.feature_fusion(graph_embed, temporal_feat)

        refined_features = self.extra_dense(fused_features)

        fused_seq_for_final_lstm = refined_features.unsqueeze(1)
        lstm_out, _ = self.final_bilstm(fused_seq_for_final_lstm)
        lstm_out = self.final_norm(lstm_out)
        final_feat = lstm_out[:, -1, :]
        final_feat = self.final_lstm_output_dropout(final_feat)

        prediction = self.output_layer(final_feat)

        return prediction



print(f"\nUsing device: {device}")

try:
   
    df_processed_balanced = pd.read_csv("processed_balanced_data.csv")
    print(" Loaded processed and balanced dataset from Step 1.")

    target_col = "TenYearCHD"
    feature_cols_for_final_model = [col for col in df_processed_balanced.columns if col != target_col]
    feature_cols_for_final_model = [col for col in feature_cols_for_final_model if pd.api.types.is_numeric_dtype(df_processed_balanced[col])]

    X_for_final_model = df_processed_balanced[feature_cols_for_final_model].values
    y_for_final_model = df_processed_balanced[target_col].values

    print(f"Loaded features shape for final model: {X_for_final_model.shape}")
    print(f"Loaded targets shape for final model: {y_for_final_model.shape}")

    window_size = 5

    temporal_sequences = []
    if len(X_for_final_model) >= window_size:
        temporal_sequences = [X_for_final_model[i:i+window_size] for i in range(len(X_for_final_model) - window_size + 1)]

    if not temporal_sequences:
        print("Error: Not enough samples to create temporal sequences with window size", window_size)
        exit()

    temporal_sequences_np = np.array(temporal_sequences)

    num_sequences = temporal_sequences_np.shape[0]
    graph_data_np = X_for_final_model[:num_sequences]
    targets_np = y_for_final_model[:num_sequences]

    graph_data_tensor = torch.tensor(graph_data_np, dtype=torch.float)
    temporal_sequences_tensor = torch.tensor(temporal_sequences_np, dtype=torch.float)
    targets_tensor = torch.tensor(targets_np, dtype=torch.float)

    print(f"Aligned graph data tensor shape: {graph_data_tensor.shape}")
    print(f"Aligned temporal sequences tensor shape: {temporal_sequences_tensor.shape}")
    print(f"Aligned targets tensor shape: {targets_tensor.shape}")


except FileNotFoundError:
    print("Warning: 'processed_balanced_data.csv' not found. Falling back to minimal preprocessing within Step 6 block.")
    try:
        df = pd.read_csv("framingham.csv")
        print(" Loaded raw dataset 'framingham.csv' for fallback preprocessing.")

        target_col = "TenYearCHD"
        features_df = df.drop(columns=[target_col])
        targets_df = df[target_col]

        num_cols = features_df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = features_df.select_dtypes(exclude=np.number).columns.tolist()
        if cat_cols:
             print(f"Warning: Found categorical columns in fallback: {cat_cols}. They will be dropped.")
             features_df = features_df.drop(columns=cat_cols)
             num_cols = features_df.columns.tolist()


        imputer = SimpleImputer(strategy="median")
        features_imputed_np = imputer.fit_transform(features_df[num_cols])
        features_imputed_df = pd.DataFrame(features_imputed_np, columns=num_cols)

        scaler = RobustScaler()
        features_scaled_np = scaler.fit_transform(features_imputed_df)
        features_scaled_df = pd.DataFrame(features_scaled_np, columns=num_cols)

        features_np = features_scaled_df.values
        targets_np = targets_df.values

        smote = SMOTE(random_state=seed)
        X_resampled_np, y_resampled_np = smote.fit_resample(features_np, targets_np)
        print(f"Fallback SMOTE-resampled shape: {X_resampled_np.shape}")

        window_size = 5
        temporal_sequences = []
        if len(X_resampled_np) >= window_size:
            temporal_sequences = [X_resampled_np[i:i+window_size] for i in range(len(X_resampled_np) - window_size + 1)]

        if not temporal_sequences:
             print("Error: Not enough samples in fallback data to create temporal sequences with window size", window_size)
             exit()

        temporal_sequences_np = np.array(temporal_sequences)

        num_sequences = temporal_sequences_np.shape[0]
        graph_data_np = X_resampled_np[:num_sequences]
        targets_np = y_resampled_np[:num_sequences]

        graph_data_tensor = torch.tensor(graph_data_np, dtype=torch.float)
        temporal_sequences_tensor = torch.tensor(temporal_sequences_np, dtype=torch.float)
        targets_tensor = torch.tensor(targets_np, dtype=torch.float)

        print(f"Fallback graph data tensor shape: {graph_data_tensor.shape}")
        print(f"Fallback temporal sequences tensor shape: {temporal_sequences_tensor.shape}")
        print(f"Fallback targets tensor shape: {targets_tensor.shape}")

    except FileNotFoundError:
         print("Fatal Error: 'framingham.csv' not found even for fallback preprocessing. Please upload the file.")
         exit()
    except Exception as e:
        print(f"An unexpected error occurred during fallback preprocessing: {e}")
        exit()


if graph_data_tensor.shape[0] == 0 or temporal_sequences_tensor.shape[0] == 0 or targets_tensor.shape[0] == 0:
    print("Error: No data available after loading/preprocessing to create dataset.")
    exit()

min_samples = min(graph_data_tensor.shape[0], temporal_sequences_tensor.shape[0], targets_tensor.shape[0])
if graph_data_tensor.shape[0] != min_samples or temporal_sequences_tensor.shape[0] != min_samples or targets_tensor.shape[0] != min_samples:
    print(f"Warning: Mismatched sample counts in tensors ({graph_data_tensor.shape[0]}, {temporal_sequences_tensor.shape[0]}, {targets_tensor.shape[0]}). Truncating to smallest size: {min_samples}")
    graph_data_tensor = graph_data_tensor[:min_samples]
    temporal_sequences_tensor = temporal_sequences_tensor[:min_samples]
    targets_tensor = targets_tensor[:min_samples]
    print(f"Adjusted tensor shapes: {graph_data_tensor.shape}, {temporal_sequences_tensor.shape}, {targets_tensor.shape}")


dataset = TensorDataset(graph_data_tensor, temporal_sequences_tensor, targets_tensor)

train_ratio = 0.7
train_size = int(train_ratio * len(dataset))
val_size = len(dataset) - train_size

if train_size == 0:
    print("Error: Not enough data to create a training set.")
    if len(dataset) > 0:
        train_size = 1 if len(dataset) > 1 else len(dataset)
        val_size = len(dataset) - train_size
        if train_size == 0:
             print("Error: Cannot create a training set from available data.")
             exit()
        print(f"Adjusted split: Using {train_size} for training and {val_size} for validation.")
    else:
        print("Error: Dataset is empty. Cannot create dataset split.")
        exit()

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

batch_size = 128

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)


print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {len(train_dataset)}")
print(f"Validation set size: {len(val_dataset)}")




if graph_data_tensor.shape[0] > 0 and temporal_sequences_tensor.shape[0] > 0:
    actual_graph_input_dim = graph_data_tensor.shape[1]
    actual_temporal_input_dim = temporal_sequences_tensor.shape[-1]
else:
     print("Error: No data tensors available for training. Cannot determine model input dimensions.")
     exit()

model = FinalPipelineModel(
    graph_input_dim=actual_graph_input_dim,
    temporal_input_dim=actual_temporal_input_dim,
    temporal_hidden_dim=256,
    temporal_num_layers=3,
    final_hidden_dim=256,
    final_output_dim=1,
    dropout_rate=0.5 
).to(device)

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4) 
criterion = WeightedFocalBCEHybridLoss(alpha=0.75, gamma=2.0, bce_weight=0.5)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True, min_lr=1e-3) 

num_epochs = 100 
early_stopping_patience = 10 


print(f"\nStarting training for up to {num_epochs} epochs with early stopping patience of {early_stopping_patience}...")

best_val_loss = float('inf')
best_val_auc = 0.0
epochs_without_improvement = 0
best_model_state = None

train_losses = []
val_losses = []
auc_history = []
val_accuracy_history = []
val_f1_history = []
train_accuracy_history = []

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    num_train_batches = len(train_loader)

    for batch_idx, (graph_data, temporal_seq, targets) in enumerate(train_loader):
        graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)

        optimizer.zero_grad()

        outputs = model(graph_data, temporal_seq)
        loss = criterion(outputs.squeeze(-1), targets.float())

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        epoch_loss += loss.item()

    avg_train_loss = epoch_loss / num_train_batches
    train_losses.append(avg_train_loss)

    all_train_targets, all_train_preds_logits = [], []
    with torch.no_grad():
        for graph_data_train, temporal_seq_train, targets_train in train_loader: # Use train_loader
            graph_data_train, temporal_seq_train, targets_train = graph_data_train.to(device), temporal_seq_train.to(device), targets_train.to(device)
            outputs_train = model(graph_data_train, temporal_seq_train)
            all_train_targets.extend(targets_train.cpu().numpy())
            all_train_preds_logits.extend(outputs_train.cpu().numpy())

    all_train_targets = np.array(all_train_targets)
    all_train_preds_logits = np.array(all_train_preds_logits).squeeze()
    all_train_preds_probs = torch.sigmoid(torch.tensor(all_train_preds_logits)).numpy()

   
    current_epoch_best_thresh = locals().get('best_thresh', 0.5) 

    if len(np.unique(all_train_preds_probs)) > 1 and len(np.unique(all_train_targets)) > 1:
        

         train_final_preds = (all_train_preds_probs >= current_epoch_best_thresh).astype(int)
         train_accuracy = accuracy_score(all_train_targets, train_final_preds)
         train_accuracy_history.append(train_accuracy)
         print(f"Epoch {epoch+1}: Train Accuracy = {train_accuracy:.4f} (using threshold {current_epoch_best_thresh:.4f})")
    else:
         print(f"Epoch {epoch+1}: Warning: Only one class or probability found in training data. Skipping training accuracy calculation.")
         train_accuracy_history.append(0.0) 


    model.train() 
    
    model.eval()
    all_targets, all_preds_logits = [], []
    validation_loss = 0.0
    num_val_batches = len(val_loader)

    with torch.no_grad():
        for graph_data, temporal_seq, targets in val_loader:
            graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)

            outputs = model(graph_data, temporal_seq)

            loss = criterion(outputs.squeeze(-1), targets.float())
            validation_loss += loss.item()

            all_targets.extend(targets.cpu().numpy())
            all_preds_logits.extend(outputs.cpu().numpy())

    current_val_loss = validation_loss / num_val_batches
    val_losses.append(current_val_loss)

    all_targets = np.array(all_targets)
    all_preds_logits = np.array(all_preds_logits).squeeze()
    all_preds_probs = torch.sigmoid(torch.tensor(all_preds_logits)).numpy()

 
    unique_targets_val = np.unique(all_targets)
    if len(unique_targets_val) < 2:
         print(f"Epoch {epoch+1}: Skipping metric calculation - Validation set contains only one class {unique_targets_val}. Val Loss = {current_val_loss:.4f}")
         scheduler.step(current_val_loss)
         auc_history.append(0.0)
         val_accuracy_history.append(0.0)
         val_f1_history.append(0.0)
         if current_val_loss < best_val_loss:
             best_val_loss = current_val_loss
             best_val_auc_for_saving = 0.0
             epochs_without_improvement = 0
             best_model_state = copy.deepcopy(model.state_dict())
             print("  Validation loss improved. Resetting early stopping counter.")
         else:
             epochs_without_improvement += 1
             print(f"  Validation loss did not improve. Early stopping counter: {epochs_without_improvement}/{early_stopping_patience}")
         continue

    if len(np.unique(all_preds_probs)) > 1:
        fpr, tpr, thresholds = roc_curve(all_targets, all_preds_probs, drop_intermediate=False)
        j_scores = tpr - fpr
        best_index = np.argmax(j_scores)
        best_thresh = thresholds[best_index]
        best_thresh = np.clip(best_thresh, 0, 1)
    else:
        print(f"Epoch {epoch+1}: Warning: All validation probabilities are the same ({all_preds_probs[0]:.4f}). Defaulting threshold to 0.5.")
        best_thresh = 0.5

    final_preds = (all_preds_probs >= best_thresh).astype(int)

    val_auc = roc_auc_score(all_targets, all_preds_probs)
    val_accuracy = accuracy_score(all_targets, final_preds)
    val_f1 = f1_score(all_targets, final_preds)

    auc_history.append(val_auc)
    val_accuracy_history.append(val_accuracy)
    val_f1_history.append(val_f1)

    print(f"Epoch {epoch+1}: Train Loss = {train_losses[-1]:.4f}, Val Loss = {val_losses[-1]:.4f}, Val AUC = {val_auc:.4f}, Accuracy = {val_accuracy:.4f}, F1 Score = {val_f1:.4f}, Best Threshold = {best_thresh:.4f}")


    if current_val_loss < best_val_loss:
        best_val_loss = current_val_loss
        best_val_auc_for_saving = val_auc
        epochs_without_improvement = 0
        best_model_state = copy.deepcopy(model.state_dict())
        print("  Validation loss improved. Resetting early stopping counter and saving model state.")
    else:
        epochs_without_improvement += 1
        print(f"  Validation loss did not improve. Early stopping counter: {epochs_without_improvement}/{early_stopping_patience}")

    scheduler.step(current_val_loss)

    if epochs_without_improvement >= early_stopping_patience:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs.")
        break


print("\n--- Final Evaluation on Validation Set ---")

if best_model_state is not None:
    print("\nLoading best model state based on lowest validation loss for final evaluation.")
    model.load_state_dict(best_model_state)
    best_val_auc = best_val_auc_for_saving
else:
    print("\nTraining finished without early stopping. Using model from the last epoch for final evaluation.")

model.eval()

all_targets_final, all_preds_logits_final = [], []
with torch.no_grad():
     for graph_data, temporal_seq, targets in val_loader:
            graph_data, temporal_seq, targets = graph_data.to(device), temporal_seq.to(device), targets.to(device)
            outputs = model(graph_data, temporal_seq)
            all_targets_final.extend(targets.cpu().numpy())
            all_preds_logits_final.extend(outputs.cpu().numpy())

all_targets_final = np.array(all_targets_final)
all_preds_logits_final = np.array(all_preds_logits_final).squeeze()
all_preds_probs_final = torch.sigmoid(torch.tensor(all_preds_logits_final)).numpy()


unique_targets_final_eval = np.unique(all_targets_final)
if len(unique_targets_final_eval) < 2:
     print("Skipping final metric calculation - Validation set contains only one class.")
else:
    if len(np.unique(all_preds_probs_final)) > 1:
        fpr_final, tpr_final, thresholds_final = roc_curve(all_targets_final, all_preds_probs_final, drop_intermediate=False)
        j_scores_final = tpr_final - fpr_final
        best_index_final = np.argmax(j_scores_final)
        best_thresh_final = thresholds_final[best_index_final]
        best_thresh_final = np.clip(best_thresh_final, 0, 1)
    else:
        print("Warning: All final validation probabilities are the same. Defaulting threshold to 0.5.")
        best_thresh_final = 0.5

    final_preds_final = (all_preds_probs_final >= best_thresh_final).astype(int)

    final_accuracy = accuracy_score(all_targets_final, final_preds_final)
    final_f1 = f1_score(all_targets_final, final_preds_final)
    final_auc = roc_auc_score(all_targets_final, all_preds_probs_final)

    print(f"\nFinal Validation Metrics (using best threshold={best_thresh_final:.4f}):")
    print(f"  Accuracy: {final_accuracy:.4f}")
    print(f"  F1 Score: {final_f1:.4f}")
    print(f"  AUC: {final_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(all_targets_final, final_preds_final))



if train_losses and val_losses and auc_history and len(train_losses) > 0:
    epochs_plotted = len(train_losses)
    epochs_range = range(1, epochs_plotted + 1)
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label='Training Loss',  linestyle='-')
    plt.plot(epochs_range, val_losses, label='Validation Loss',  linestyle='-')
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    if len(auc_history) == epochs_plotted:
         plt.plot(epochs_range, auc_history, label='Validation AUC', color='green', linestyle='-')
    else:
         plt.plot(range(1, len(auc_history) + 1), auc_history, label='Validation AUC (calculated)', color='green', linestyle='-')
         print(f"Warning: Number of AUC values ({len(auc_history)}) differs from number of epochs ({epochs_plotted}). Plotting based on available AUCs.")

    plt.title("Validation AUC over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("AUC Score")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
else:
    print("\nSkipping plotting: No data recorded for training/validation metrics.")
