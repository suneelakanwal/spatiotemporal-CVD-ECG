

# Plot accuracy
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot loss
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()




# Predict
y_pred = fusion_model.predict([X_seq, gcn_output])
y_pred_labels = (y_pred > 0.5).astype(int)

# Evaluation
print(classification_report(y_seq, y_pred_labels))
print(confusion_matrix(y_seq, y_pred_labels))

