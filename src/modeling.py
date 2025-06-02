# 6. Visualize Node Embeddings (T-SNE)

print("\n--- Visualizing Node Embeddings (T-SNE) ---")
import matplotlib as mpl

# Set matplotlib parameters for publication-style black text
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],  # Or "Computer Modern" for LaTeX default
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "legend.edgecolor": "black",
    "figure.dpi": 300
})

# Ensure embeddings are on CPU and as NumPy array for t-SNE
embeddings_np = node_embeddings.cpu().numpy()

# Use a subset for t-SNE if the dataset is very large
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
scatter = plt.scatter(
    embeddings_2d[:, 0],
    embeddings_2d[:, 1],
    c=targets_subset,
    cmap='coolwarm',
    alpha=0.7,
    edgecolors='k',
    linewidths=0.3
)

plt.title("T-SNE Projection of GAT Node Embeddings", fontsize=14)
plt.xlabel("T-SNE Dimension 1", fontsize=12)
plt.ylabel("T-SNE Dimension 2", fontsize=12)

legend_labels = ['No CHD (0)', 'CHD (1)']
legend = plt.legend(*scatter.legend_elements(), title="TenYearCHD", loc="best", fontsize=10, title_fontsize=11)
legend.get_texts()[0].set_text(legend_labels[0])
legend.get_texts()[1].set_text(legend_labels[1])

plt.tight_layout()
plt.show() # Display the plot before saving and closing
plt.savefig("tsne_gat_embeddings.pdf", format="pdf", bbox_inches='tight')
plt.savefig("tsne_gat_embeddings.png", format="png", dpi=300, bbox_inches='tight')
plt.close()

print("✅ Saved high-quality scatter plot as 'tsne_gat_embeddings.pdf' and 'tsne_gat_embeddings.png'")
print("\n✅ Step 2: Graph Creation and GAT Node Embedding Complete!")
