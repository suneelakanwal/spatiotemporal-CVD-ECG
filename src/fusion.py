from tensorflow.keras.layers import LSTM, Bidirectional, Concatenate, Dense, Input
from tensorflow.keras.models import Model

# Inputs
seq_input = Input(shape=(X_seq.shape[1], X_seq.shape[2]))   # (5, 15)
gcn_input = Input(shape=(gcn_output.shape[1],))             # (64,)

# Bi-LSTM
lstm_out = Bidirectional(LSTM(64))(seq_input)  # Output shape: (128,)

# Fusion
fusion = Concatenate()([lstm_out, gcn_input])  # Shape: (192,)

# Dense classifier
dense1 = Dense(64, activation='relu')(fusion)
dense2 = Dense(32, activation='relu')(dense1)
output = Dense(1, activation='sigmoid')(dense2)

# Build model
fusion_model = Model(inputs=[seq_input, gcn_input], outputs=output)
fusion_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
history = fusion_model.fit(
    [X_seq, gcn_output],
    y_seq,
    validation_split=0.2,
    epochs=20,
    batch_size=32
)

#Add Attention Layer (Bi-LSTM + Attention)
from tensorflow.keras.layers import Dense, Softmax, Multiply, Lambda

def attention_block(inputs):
    # inputs: (batch, timesteps, features)
    
    # Step 1: attention weights
    attention = Dense(1, activation='tanh')(inputs)          # (batch, timesteps, 1)
    attention = Softmax(axis=1)(attention)                   # softmax across time

    # Step 2: apply attention
    weighted = Multiply()([inputs, attention])               # (batch, timesteps, features)
    context = Lambda(lambda x: tf.reduce_sum(x, axis=1))(weighted)  # (batch, features)
    return context

# Bi-LSTM with attention
lstm_seq = Bidirectional(LSTM(64, return_sequences=True))(seq_input)
attn_out = attention_block(lstm_seq)  # (batch, 128)

# Fusion with GCN
fusion = Concatenate()([attn_out, gcn_input])

dense1 = Dense(64, activation='relu')(fusion)
dense2 = Dense(32, activation='relu')(dense1)
output = Dense(1, activation='sigmoid')(dense2)

history = fusion_model.fit(
    [X_seq, gcn_output],
    y_seq,
    validation_split=0.2,
    epochs=20,
    batch_size=32
)
