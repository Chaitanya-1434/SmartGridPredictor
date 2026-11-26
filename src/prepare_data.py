
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

# Load simulated grid data
df = pd.read_csv("dataset/ieee118_grid_timeseries.csv")

features = [
    "load_factor",
    "bus_53_voltage_pu",
    "bus_53_angle_degree"
]

data = df[features].values

# Chronological split BEFORE fitting the scaler
split_point = int(len(data) * 0.8)

scaler = MinMaxScaler()
scaler.fit(data[:split_point])

# Transform using training-only scaling parameters
scaled_data = scaler.transform(data)

# Generate 24-hour sequences
X_train, y_train = [], []
X_test, y_test = [], []

for i in range(24, len(scaled_data)):
    sequence = scaled_data[i-24:i]
    target = scaled_data[i, 1]

    if i < split_point:
        X_train.append(sequence)
        y_train.append(target)
    else:
        X_test.append(sequence)
        y_test.append(target)

X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

# Save processed data
os.makedirs("dataset/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.save("dataset/processed/X_train.npy", X_train)
np.save("dataset/processed/X_test.npy", X_test)
np.save("dataset/processed/y_train.npy", y_train)
np.save("dataset/processed/y_test.npy", y_test)

joblib.dump(scaler, "models/scaler.pkl")

print("Data preparation complete!")
print("Training input:", X_train.shape)
print("Testing input:", X_test.shape)
print("Training targets:", y_train.shape)
print("Testing targets:", y_test.shape)
print("Scaler fitted only on training data.")

