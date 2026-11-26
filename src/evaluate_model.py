
import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Force CPU
tf.config.set_visible_devices([], "GPU")

# Load test data and scaler
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")
scaler = joblib.load("models/scaler.pkl")

# Load trained model
model = tf.keras.models.load_model("models/voltage_lstm.keras")

# LSTM predictions (scaled)
pred_scaled = model.predict(X_test, verbose=0).flatten()

# Persistence baseline: next voltage = latest observed voltage
baseline_scaled = X_test[:, -1, 1]

# Convert scaled voltage back to actual p.u.
def inverse_voltage(values):
    dummy = np.zeros((len(values), 3))
    dummy[:, 1] = values
    return scaler.inverse_transform(dummy)[:, 1]

actual = inverse_voltage(y_test)
predicted = inverse_voltage(pred_scaled)
baseline = inverse_voltage(baseline_scaled)

# Calculate metrics
def evaluate(name, true, pred):
    mae = mean_absolute_error(true, pred)
    rmse = np.sqrt(mean_squared_error(true, pred))
    r2 = r2_score(true, pred)

    print(f"\n{name}")
    print(f"MAE:  {mae:.6f} p.u.")
    print(f"RMSE: {rmse:.6f} p.u.")
    print(f"R2:   {r2:.6f}")

print("===== VOLTAGE FORECAST EVALUATION =====")

evaluate("LSTM MODEL", actual, predicted)
evaluate("PERSISTENCE BASELINE", actual, baseline)

print("\n===== SAMPLE PREDICTIONS =====")
for i in range(10):
    print(
        f"Actual: {actual[i]:.5f} | "
        f"LSTM: {predicted[i]:.5f} | "
        f"Baseline: {baseline[i]:.5f} p.u."
    )

print("\nEvaluation complete.")

# ===== EARLY WARNING DETECTION =====

threshold = 0.95

# Classify actual and predicted voltage conditions
actual_warning = actual < threshold
predicted_warning = predicted < threshold

# Confusion matrix components
TP = np.sum(actual_warning & predicted_warning)
FP = np.sum(~actual_warning & predicted_warning)
FN = np.sum(actual_warning & ~predicted_warning)
TN = np.sum(~actual_warning & ~predicted_warning)

# Calculate warning metrics
precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

accuracy = (TP + TN) / len(actual_warning)

print("\n===== EARLY WARNING EVALUATION =====")
print(f"Warning threshold: {threshold} p.u.")
print(f"True Positives:  {TP}")
print(f"False Positives: {FP}")
print(f"False Negatives: {FN}")
print(f"True Negatives:  {TN}")

print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"Accuracy:  {accuracy:.4f}")

print("\nEarly warning evaluation complete.")


