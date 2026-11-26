import numpy as np


def predict_scenario_voltage(model, scaler, df, scenario):
    """
    Predict next-hour Bus 53 voltage using:
    23 historical observations + 1 simulated scenario observation.
    """

    if not scenario.get("converged"):
        raise ValueError("Cannot forecast: power-flow simulation failed.")

    features = [
        "load_factor",
        "bus_53_voltage_pu",
        "bus_53_angle_degree"
    ]

    # Get the latest 23 historical observations
    history = df[features].tail(23).values

    # Construct the latest observation from Pandapower
    scenario_row = np.array([[
        scenario["load_percentage"] / 100.0,
        scenario["voltage_pu"],
        scenario["angle_degree"]
    ]])

    # Combine 23 historical observations with scenario
    sequence = np.vstack([history, scenario_row])

    # Apply the same scaler used during model training
    scaled_sequence = scaler.transform(sequence)

    # LSTM expects (batch, timesteps, features)
    X = scaled_sequence.reshape(1, 24, 3)

    # Predict next-hour voltage
    prediction_scaled = model.predict(X, verbose=0)

    # Reverse scaling for voltage feature (column 1)
    dummy = np.zeros((1, 3))
    dummy[0, 1] = prediction_scaled.flatten()[0]

    prediction = scaler.inverse_transform(dummy)[0, 1]

    return float(prediction)
