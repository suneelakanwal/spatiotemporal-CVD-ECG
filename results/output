 Plot Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()


precision = precision_score(all_targets, final_preds)
recall = recall_score(all_targets, final_preds)
f1 = f1_score(all_targets, final_preds)

print("Precision: {:.4f}".format(precision))
print("Recall:    {:.4f}".format(recall))
print("F1 Score:  {:.4f}".format(f1))


report = classification_report(all_targets, final_preds, target_names=["Negative", "Positive"])
print("\nClassification Report:\n", report)


#   all_targets: a 1D NumPy array of binary true labels (0 or 1)
#   all_preds_probs: a 1D NumPy array of predicted probabilities (values between 0 and 1)

# all_targets = np.concatenate(all_targets).flatten()
# all_preds_logits = np.concatenate(all_preds).flatten()
# all_preds_probs = torch.sigmoid(torch.tensor(all_preds_logits)).numpy().flatten()

fpr, tpr, thresholds = roc_curve(all_targets, all_preds_probs)

auc_value = roc_auc_score(all_targets, all_preds_probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % auc_value)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()


