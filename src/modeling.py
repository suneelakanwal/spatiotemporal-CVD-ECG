import numpy as np

def create_sliding_windows(X, y, window_size=5, stride=1):
    X_seq, y_seq = [], []
    for i in range(0, len(X) - window_size + 1, stride):
        X_seq.append(X[i:i+window_size].values)
        y_seq.append(y[i+window_size-1])  
    return np.array(X_seq), np.array(y_seq)

# Apply sliding window
window_size = 5
stride = 1
X_seq, y_seq = create_sliding_windows(X_train_balanced, y_train_balanced, window_size, stride)

print(" Sliding windows created")
print("Input sequence shape:", X_seq.shape)   
print("Target shape:", y_seq.shape)

#Bi-LSTM model

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([
    Dense(64, activation='relu', input_shape=(15,)),  
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')  
])

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])  

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32
)

#Graph Learning Layer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def learn_graph(X_seq):
    """
    X_seq: shape (n_samples, window_size, n_features)
    Returns: adjacency matrix (n_samples x n_samples)
    """
    # Flatten the temporal sequence for graph similarity
    n_samples = X_seq.shape[0]
    flattened = X_seq.reshape(n_samples, -1)  # (samples, window_size * features)

    # Compute cosine similarity between sequences
    similarity_matrix = cosine_similarity(flattened)

    # Optional: thresholding to sparsify
    threshold = 0.5
    adjacency = (similarity_matrix >= threshold).astype(float)

    np.fill_diagonal(adjacency, 0)  # Remove self-loops if needed

    return adjacency


adj_matrix = learn_graph(X_seq)
print("✅ Adjacency matrix computed!")
print("Adjacency shape:", adj_matrix.shape)

#Custom Graph Convolution Layer
import tensorflow as tf

class GraphConvolution(tf.keras.layers.Layer):
    def __init__(self, output_dim, activation=None):
        super(GraphConvolution, self).__init__()
        self.output_dim = output_dim
        self.activation = activation

    def build(self, input_shape):
        self.kernel = self.add_weight(name='kernel',
                                      shape=(int(input_shape[0][-1]), self.output_dim),
                                      initializer='glorot_uniform',
                                      trainable=True)

    def call(self, inputs):
        X, A = inputs  
        AX = tf.matmul(A, X)
        out = tf.matmul(AX, self.kernel)
        if self.activation:
            out = self.activation(out)
        return out


X_graph_input = X_seq.reshape((X_seq.shape[0], -1))  


X_tensor = tf.convert_to_tensor(X_graph_input, dtype=tf.float32)
A_tensor = tf.convert_to_tensor(adj_matrix, dtype=tf.float32)


X_input = tf.keras.Input(shape=(X_graph_input.shape[1],))     
A_input = tf.keras.Input(shape=(X_graph_input.shape[0],))     


gcn_1 = GraphConvolution(128, activation=tf.nn.relu)([X_input, A_input])
gcn_2 = GraphConvolution(64, activation=tf.nn.relu)([gcn_1, A_input])


gcn_model = tf.keras.Model(inputs=[X_input, A_input], outputs=gcn_2)

# Step 6: Run the model on the TENSOR inputs
gcn_output = gcn_model([X_tensor, A_tensor])
print(" GCN output shape:", gcn_output.shape)




