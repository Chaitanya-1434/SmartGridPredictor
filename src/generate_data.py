import os
import numpy as np
import pandas as pd
import pandapower as pp

# Reproducibility
np.random.seed(42)

# Configuration
OUTPUT_DIR = "dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TIME_STEPS = 500  # One year of hourly observations
NUM_BUSES = 118

print("Loading IEEE 118-bus network...")
net = pp.networks.case118()

# Preserve original network loads
base_p = net.load.p_mw.values.copy()
base_q = net.load.q_mvar.values.copy()

records = []

print("Simulating one year of hourly grid operation...")

for hour in range(TIME_STEPS):

    # Daily and seasonal demand patterns
    daily_factor = (
        1.0
        + 0.12 * np.sin(2 * np.pi * (hour % 24) / 24 - np.pi / 2)
    )

    seasonal_factor = (
        1.0
        + 0.10 * np.sin(2 * np.pi * hour / TIME_STEPS)
    )

    # Smooth random variation in demand
    if hour == 0:
        random_factor = 1.0
    else:
        random_factor = 0.95 * random_factor + 0.05 * np.random.normal(1.0, 0.025)

    load_factor = daily_factor * seasonal_factor * random_factor
    load_factor = np.clip(load_factor, 0.75, 1.25)

    # Apply demand to the original network
    net.load.loc[:, "p_mw"] = base_p * load_factor
    net.load.loc[:, "q_mvar"] = base_q * load_factor

    try:
        pp.runpp(net, algorithm="nr", numba=True)

        if not net.converged:
            continue

        # Record voltage and angle at every bus
        row = {"hour": hour, "load_factor": load_factor}

        for bus in range(NUM_BUSES):
            row[f"bus_{bus+1}_voltage_pu"] = net.res_bus.vm_pu.iloc[bus]
            row[f"bus_{bus+1}_angle_degree"] = net.res_bus.va_degree.iloc[bus]

        records.append(row)

    except Exception:
        print(f"Power flow failed at hour {hour}")

    if (hour + 1) % 500 == 0:
        print(f"Completed {hour + 1}/{TIME_STEPS} hours")

# Save dataset
df = pd.DataFrame(records)
output_path = os.path.join(OUTPUT_DIR, "ieee118_grid_timeseries.csv")
df.to_csv(output_path, index=False)

print("\nSimulation complete!")
print("Successful time steps:", len(df))
print("Dataset shape:", df.shape)
print("Saved to:", output_path)
