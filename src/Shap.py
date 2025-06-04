

processed_features = [col for col in df_processed.columns if col != "TenYearCHD"]
print("Number of processed features:", len(processed_features))  


features_np = df_processed[processed_features].values   
targets_np = df_processed["TenYearCHD"].values          
print(f"Processed dataset size for SHAP: {len(features_np)}")


window_size = 5
num_records = features_np.shape[0]
if num_records < window_size:
    print("Error: Not enough samples to create temporal windows.")
    exit()

full_temporal_sequences_list = []
for i in range(0, num_records - window_size + 1):
    window = features_np[i: i + window_size]   
    full_temporal_sequences_list.append(window)
full_temporal_sequences_np = np.array(full_temporal_sequences_list)  

full_graph_data_np_aligned = features_np[window_size - 1:]  
full_targets_np_aligned = targets_np[window_size - 1:]        


full_graph_data_tensor_aligned  = torch.tensor(full_graph_data_np_aligned, dtype=torch.float)
full_temporal_sequences_tensor    = torch.tensor(full_temporal_sequences_np, dtype=torch.float)
full_targets_tensor_aligned       = torch.tensor(full_targets_np_aligned, dtype=torch.float)

print(f"Aligned dataset size: {len(full_graph_data_tensor_aligned)}")
print(f"Shape of graph data (aligned): {full_graph_data_tensor_aligned.shape}")       
print(f"Shape of temporal sequences: {full_temporal_sequences_tensor.shape}")        
print(f"Shape of targets (aligned): {full_targets_tensor_aligned.shape}")


model.to(device)
model.eval()
print("\nLoaded trained model and moved to device.")

background_size = min(200, len(full_graph_data_tensor_aligned))
background_graph   = full_graph_data_tensor_aligned[:background_size].to(device)  
background_temporal = full_temporal_sequences_tensor[:background_size].to(device)    
print(f"\nUsing {background_size} samples for explainer background.")
print(f"Background graph shape: {background_graph.shape}")
print(f"Background temporal shape: {background_temporal.shape}")


explainer = shap.GradientExplainer(model, [background_graph, background_temporal])



all_sample_graph_data      = full_graph_data_tensor_aligned.to(device)
all_sample_temporal_sequences = full_temporal_sequences_tensor.to(device)
num_samples = len(all_sample_graph_data)
print(f"\nAttempting to compute SHAP values for {num_samples} samples.")

batch_size_shap = 64
all_shap_values_graph = []
all_shap_values_temporal = []


original_training_state = model.training
model.train()


original_cudnn_state = torch.backends.cudnn.enabled
torch.backends.cudnn.enabled = False
print("Temporarily disabling cuDNN for SHAP computation.")

try:
    for i in range(0, num_samples, batch_size_shap):
        batch_graph    = all_sample_graph_data[i:i+batch_size_shap]
        batch_temporal = all_sample_temporal_sequences[i:i+batch_size_shap]
        current_batch = (i // batch_size_shap) + 1
        total_batches = (num_samples + batch_size_shap - 1) // batch_size_shap
        print(f"Processing batch {current_batch}/{total_batches}...")
        batch_shap_values = explainer.shap_values([batch_graph, batch_temporal])
        
        all_shap_values_graph.append(batch_shap_values[0])
        all_shap_values_temporal.append(batch_shap_values[1])
except Exception as e:
    print(f"Error during SHAP batch computation: {e}")
finally:
    torch.backends.cudnn.enabled = original_cudnn_state
    if not original_training_state:
        model.eval()
    print("cuDNN state restored and model training state reset.")

if all_shap_values_graph and all_shap_values_temporal and all_shap_values_graph[0].shape[0] > 0:
    all_shap_values_graph_np = np.concatenate(all_shap_values_graph, axis=0)
    all_shap_values_temporal_np = np.concatenate(all_shap_values_temporal, axis=0)
    print("\nBatched SHAP value computation complete.")
    print("Shape of all graph SHAP values:", all_shap_values_graph_np.shape)
    print("Shape of all temporal SHAP values:", all_shap_values_temporal_np.shape)
    np.save("all_graph_shap_values.npy", all_shap_values_graph_np)
    np.save("all_temporal_shap_values.npy", all_shap_values_temporal_np)
    print("All SHAP values saved.")
else:
    print("SHAP value computation did not complete successfully.")


print("\nGenerating Global SHAP Summary Plot for Graph Features...")
shap.summary_plot(
    all_shap_values_graph_np,
    all_sample_graph_data.detach().cpu().numpy(),
    feature_names=processed_features,
    plot_type="dot"
)
plt.show()


time_steps = all_sample_temporal_sequences.shape[1]  
temporal_feature_names_flat = []
for t in range(time_steps):
    for feat in processed_features:
        temporal_feature_names_flat.append(f"{feat}_t{t+1}")

all_sample_temporal_flat_np = all_sample_temporal_sequences.reshape(
    all_sample_temporal_sequences.shape[0], -1
).detach().cpu().numpy()

all_shap_values_temporal_flat_np = all_shap_values_temporal_np.reshape(
    all_shap_values_temporal_np.shape[0], -1
)

assert len(temporal_feature_names_flat) == all_sample_temporal_flat_np.shape[1], \
    f"Mismatch in flattened temporal feature count. Expected {all_sample_temporal_flat_np.shape[1]}, got {len(temporal_feature_names_flat)}"

print("\nGenerating Global SHAP Summary Plot for Temporal Features")
shap.summary_plot(
    all_shap_values_temporal_flat_np,
    all_sample_temporal_flat_np,
    feature_names=temporal_feature_names_flat,
    plot_type="dot",
    max_display=50  
)
plt.show()
