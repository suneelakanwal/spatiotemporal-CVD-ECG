
features = ['male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 
            'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
            'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']


for graph_data, temporal_seq, _ in val_loader:
    background_graph = graph_data[:50].float().to(device)     
    background_temporal = temporal_seq[:50].float().to(device)   
    break

final_model.eval()

explainer = shap.GradientExplainer(final_model, [background_graph, background_temporal])

for graph_data, temporal_seq, _ in val_loader:
    sample_graph = graph_data[:10].float().to(device)     
    sample_temporal = temporal_seq[:10].float().to(device)   
    break

shap_values = explainer.shap_values([sample_graph, sample_temporal])

graph_feature_names = features   

sample_graph_np = sample_graph.detach().cpu().numpy()

shap.summary_plot(shap_values[0], sample_graph_np, 
                  feature_names=graph_feature_names, 
                  plot_type="dot", show=True)

sample_temporal_flat = sample_temporal.reshape(sample_temporal.shape[0], -1)  
shap_values_temporal_flat = shap_values[1].reshape(sample_temporal.shape[0], -1)

time_steps = sample_temporal.shape[1]  
temporal_feature_names = []
for t in range(time_steps):
    for feat in features:
        temporal_feature_names.append(f"{feat}_t{t+1}")

assert len(temporal_feature_names) == sample_temporal_flat.shape[1]

sample_temporal_flat_np = sample_temporal_flat.detach().cpu().numpy()

shap.summary_plot(shap_values_temporal_flat, sample_temporal_flat_np, 
                  feature_names=temporal_feature_names, 
                  plot_type="dot", show=True)




features = ['male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 
            'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
            'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']


plt.rcParams["figure.figsize"] = (12, 8)

background_graph, background_temporal, _ = next(iter(val_loader))
background_graph = background_graph.float().to(device)      
background_temporal = background_temporal.float().to(device)  

with torch.no_grad():
    background_preds = final_model(background_graph, background_temporal)
expected_value = background_preds.mean().detach().cpu().numpy().item()
print("Computed expected value (baseline) from background samples:", expected_value)

sample_found = False
for graph_data, temporal_seq, labels in val_loader:
    sample_graph = graph_data[:1].float().to(device)        
    sample_temporal = temporal_seq[:1].float().to(device)     
    with torch.no_grad():
        pred = final_model(sample_graph, sample_temporal).detach().cpu().numpy().item()
    if abs(pred - expected_value) > 0.01:   
        sample_found = True
        print("Selected sample with prediction =", pred, " (diff =", abs(pred - expected_value), ")")
        break

if not sample_found:
   
    graph_data, temporal_seq, labels = next(iter(val_loader))
    sample_graph = graph_data[:1].float().to(device)
    sample_temporal = temporal_seq[:1].float().to(device)
    with torch.no_grad():
        pred = final_model(sample_graph, sample_temporal).detach().cpu().numpy().item()
    print("No sample with large deviation found. Using first sample with prediction =", pred)

explainer = shap.GradientExplainer(final_model, [background_graph, background_temporal])

shap_values = explainer.shap_values([sample_graph, sample_temporal])

graph_feature_names = features 
time_steps = sample_temporal.shape[1]  
temporal_feature_names = []
for t in range(time_steps):
    for feat in features:
        temporal_feature_names.append(f"{feat}_t{t+1}")

sample_temporal_flat = sample_temporal.reshape(sample_temporal.shape[0], -1)  
shap_values_temporal_flat = shap_values[1].reshape(sample_temporal.shape[0], -1)


graph_shap_vals = shap_values[0][0].squeeze()    
temporal_shap_vals = shap_values[1][0].flatten()   
print("\nGraph SHAP values:")
print(graph_shap_vals)
print("Graph base (expected) value:", expected_value)
print("\nTemporal SHAP values:")
print(temporal_shap_vals)
print("Temporal base (expected) value:", expected_value)

graph_explanation = shap.Explanation(
    values=graph_shap_vals,
    base_values=np.array([expected_value]),
    feature_names=graph_feature_names
)

temporal_explanation = shap.Explanation(
    values=temporal_shap_vals,
    base_values=np.array([expected_value]),
    feature_names=temporal_feature_names
)

print("\nPlotting Graph Features Waterfall Plot")
graph_waterfall = shap.plots.waterfall(graph_explanation, max_display=len(graph_feature_names))
display(graph_waterfall)

print("\nPlotting Temporal Features Waterfall Plot")
try:
    temporal_waterfall = shap.plots.waterfall(temporal_explanation, max_display=len(temporal_feature_names))
    display(temporal_waterfall)
except Exception as e:
    print("Error plotting temporal waterfall:", e)
    print("Falling back to a summary plot for the temporal branch.")
    shap.summary_plot(shap_values_temporal_flat, sample_temporal_flat.detach().cpu().numpy(), 
                      feature_names=temporal_feature_names)

