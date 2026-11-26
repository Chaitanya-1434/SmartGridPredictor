
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Force CPU execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load prepared dataset
X_train = np.load("dataset/processed/X_train.npy")
X_test = np.load("dataset/processed/X_test.npy")
y_train = np.load("dataset/processed/y_train.npy")
y_test = np.load("dataset/processed/y_test.npy")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Build LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(24, 3)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

# Early stopping
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate model
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

# Generate predictions
predictions = model.predict(X_test, verbose=0).flatten()

# Calculate regression metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== MODEL PERFORMANCE =====")
print(f"Test Loss (MSE): {test_loss:.6f}")
print(f"MAE: {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"R2 Score: {r2:.4f}")

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/voltage_lstm.keras")

# Save training history
np.save("outputs/training_history.npy", history.history["loss"])

# Save predictions
np.save("outputs/predictions.npy", predictions)

print("\nModel saved: models/voltage_lstm.keras")
print("Predictions saved: outputs/predictions.npy")

