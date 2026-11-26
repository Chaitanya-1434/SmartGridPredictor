import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt

# Force CPU execution
tf.config.set_visible_devices([], "GPU")

# Load test data
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")
scaler = joblib.load("models/scaler.pkl")

# Load trained LSTM
model = tf.keras.models.load_model("models/voltage_lstm.keras")

# Generate predictions
pred_scaled = model.predict(X_test, verbose=0).flatten()

# Convert scaled voltage into actual p.u.
def inverse_voltage(values):
    dummy = np.zeros((len(values), 3))
    dummy[:, 1] = values
    return scaler.inverse_transform(dummy)[:, 1]

actual = inverse_voltage(y_test)
predicted = inverse_voltage(pred_scaled)

# Load original dataset for time-step reference
df = pd.read_csv("dataset/ieee118_grid_timeseries.csv")

# Test targets correspond to original rows 400-499
hours = df["hour"].iloc[400:500].values

# Plot
plt.figure(figsize=(14, 6))

plt.plot(hours, actual, label="Actual Voltage", linewidth=2)
plt.plot(hours, predicted, label="LSTM Forecast", linewidth=2, linestyle="--")

plt.axhline(
    y=0.95,
    color="orange",
    linestyle=":",
    linewidth=2,
    label="Early Warning Threshold (0.95 p.u.)"
)

plt.axhline(
    y=0.94,
    color="red",
    linestyle=":",
    linewidth=2,
    label="Operating Limit (0.94 p.u.)"
)

plt.title("IEEE 118-Bus Grid: Bus 53 Voltage Forecast")
plt.xlabel("Simulation Hour")
plt.ylabel("Voltage Magnitude (p.u.)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save graph
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/voltage_forecast.png", dpi=300)

print("Forecast visualization saved!")
print("Location: outputs/voltage_forecast.png")

