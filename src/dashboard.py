import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import time
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import plotly.graph_objects as go
import psutil

from scenario_simulation import simulate_load_scenario

tf.config.set_visible_devices([], "GPU")

st.set_page_config(
    page_title="SmartGrid Predictor",
    page_icon="⚡",
    layout="wide"
)

# ==============================
# LOAD MODEL AND PROJECT DATA
# ==============================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/voltage_lstm.keras")


@st.cache_resource
def load_scaler():
    return joblib.load("models/scaler.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("dataset/ieee118_grid_timeseries.csv")


model = load_model()
scaler = load_scaler()
df = load_data()

FEATURES = [
    "load_factor",
    "bus_53_voltage_pu",
    "bus_53_angle_degree"
]

# ==============================
# FORECAST FUNCTION
# ==============================

def predict_next_voltage(history):

    sequence = history[FEATURES].tail(24).values

    scaled_sequence = scaler.transform(sequence)
    X = scaled_sequence.reshape(1, 24, 3)

    prediction_scaled = model.predict(X, verbose=0)

    dummy = np.zeros((1, 3))
    dummy[0, 1] = prediction_scaled.flatten()[0]

    prediction = scaler.inverse_transform(dummy)[0, 1]

    return float(prediction), X


# ==============================
# INITIALIZE LIVE STATE
# ==============================

if "live_history" not in st.session_state:
    st.session_state.live_history = df[FEATURES].tail(24).copy()

    st.session_state.live_step = 0

    initial_hours = df["hour"].tail(24).tolist()
    initial_voltages = df["bus_53_voltage_pu"].tail(24).tolist()

    st.session_state.live_hours = initial_hours
    st.session_state.live_actual = initial_voltages
    st.session_state.live_predicted = [None] * 24

    st.session_state.last_live_prediction = None
    st.session_state.last_live_actual = None
    st.session_state.last_live_error = None
    st.session_state.last_live_load = None
    st.session_state.last_live_X = None


# ==============================
# HEADER
# ==============================

st.title("⚡ SmartGrid Predictor")

st.caption(
    "IEEE 118-Bus Grid Monitoring and "
    "Live LSTM-Based Voltage Forecasting"
)

st.info(
    "Simulation mode: The system generates new grid observations "
    "using Pandapower. These are simulated conditions, not live "
    "utility measurements."
)

# ==============================
# LIVE GRID SIMULATION
# ==============================

st.markdown("---")
st.subheader("🔴 Live Grid Simulation & Forecasting")

st.write(
    "The system continuously simulates changing grid demand, "
    "monitors Bus 53 voltage and forecasts the next-hour voltage "
    "using the latest 24 observations."
)

enable_live = st.checkbox(
    "Enable automatic live simulation",
    value=True
)

st.caption("Simulation refresh interval: 5 seconds")

@st.fragment(run_every="5s")
def live_grid_monitor():

    if not enable_live:
        st.info("Live simulation is paused.")
        return

    history = st.session_state.live_history

    # Forecast using the latest 24 actual observations
    try:
        forecast, live_X = predict_next_voltage(history)
    except Exception as error:
        st.error(f"LSTM forecasting failed: {error}")
        return

    # Smoothly changing simulated load demand
    step = st.session_state.live_step + 1

    load_percentage = int(
        round(100 + 8 * np.sin(2 * np.pi * step / 24))
    )

    # Generate the next grid observation
    result = simulate_load_scenario(
        load_percentage,
        disturbance_percentage=0
    )

    if not result["converged"]:
        st.error(
            "Power-flow simulation failed: "
            + result.get("error", "Unknown error")
        )
        return

    actual_voltage = result["voltage_pu"]
    actual_angle = result["angle_degree"]

    next_hour = int(st.session_state.live_hours[-1]) + 1

    # Append the new actual simulation observation
    new_row = pd.DataFrame([{
        "load_factor": load_percentage / 100.0,
        "bus_53_voltage_pu": actual_voltage,
        "bus_53_angle_degree": actual_angle
    }])

    st.session_state.live_history = pd.concat(
        [history, new_row],
        ignore_index=True
    ).tail(24)

    # Store the prediction and its actual result
    st.session_state.live_hours.append(next_hour)
    st.session_state.live_actual.append(actual_voltage)
    st.session_state.live_predicted.append(forecast)

    st.session_state.last_live_prediction = forecast
    st.session_state.last_live_actual = actual_voltage
    st.session_state.last_live_error = actual_voltage - forecast
    st.session_state.last_live_load = load_percentage
    st.session_state.last_live_X = live_X

    st.session_state.live_step = step

    # Keep the graph focused on recent observations
    st.session_state.live_hours = st.session_state.live_hours[-48:]
    st.session_state.live_actual = st.session_state.live_actual[-48:]
    st.session_state.live_predicted = st.session_state.live_predicted[-48:]

    # Live metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Simulated Bus 53 Voltage",
        f"{actual_voltage:.5f} p.u."
    )

    col2.metric(
        "LSTM Next-Hour Forecast",
        f"{forecast:.5f} p.u."
    )

    col3.metric(
        "Grid Load Demand",
        f"{load_percentage}%"
    )

    col4.metric(
        "Forecast Error",
        f"{actual_voltage - forecast:+.5f} p.u."
    )

    # Voltage status
    if actual_voltage < 0.94:
        st.error("OPERATING LIMIT VIOLATION: Bus 53 voltage below 0.94 p.u.")
    elif actual_voltage < 0.95:
        st.warning("EARLY WARNING: Bus 53 voltage below 0.95 p.u.")
    else:
        st.success("NORMAL: Bus 53 voltage is at or above 0.95 p.u.")

    # Live graph
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=st.session_state.live_hours,
        y=st.session_state.live_actual,
        mode="lines+markers",
        name="Simulated Actual Voltage",
        line=dict(color="#2196F3", width=2.5)
    ))

    fig.add_trace(go.Scatter(
        x=st.session_state.live_hours,
        y=st.session_state.live_predicted,
        mode="lines+markers",
        name="LSTM Forecast",
        line=dict(color="#FF9800", width=2.5, dash="dash")
    ))

    fig.add_hline(
        y=0.95,
        line_dash="dash",
        line_color="red",
        annotation_text="Early Warning (0.95 p.u.)"
    )

    fig.add_hline(
        y=0.94,
        line_dash="dot",
        line_color="purple",
        annotation_text="Operating Limit (0.94 p.u.)"
    )

    fig.update_layout(
        title="Live Bus 53 Voltage Monitoring and Forecasting",
        xaxis_title="Simulation Hour",
        yaxis_title="Voltage (p.u.)",
        height=500,
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Latest simulated hour: {next_hour} | "
        "Forecasts are compared with the subsequent simulated observation."
    )


live_grid_monitor()


# ==============================
# WHAT-IF LOAD SIMULATION
# ==============================

st.markdown("---")
st.subheader("⚡ What-If Load Simulation")

st.write(
    "Manually adjust grid demand and observe how Bus 53 "
    "and the complete IEEE 118-bus network respond."
)

load_percentage = st.slider(
    "Grid Load Demand (%)",
    min_value=80,
    max_value=123,
    value=100,
    step=1
)

disturbance_percentage = st.slider(
    "Sudden Load Disturbance (%)",
    min_value=0,
    max_value=20,
    value=0,
    step=1,
    help="Additional demand applied across all grid loads."
)

if st.button("Run Load Simulation", type="primary"):

    result = simulate_load_scenario(
        load_percentage,
        disturbance_percentage
    )

    if result["converged"]:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Simulated Bus 53 Voltage",
            f"{result['voltage_pu']:.5f} p.u."
        )

        col2.metric(
            "Voltage Phase Angle",
            f"{result['angle_degree']:.3f}°"
        )

        col3.metric(
            "Grid Load Demand",
            f"{load_percentage}%"
        )

        if result["violation"]:
            st.error("OPERATING LIMIT VIOLATION: Voltage below 0.94 p.u.")
        elif result["warning"]:
            st.warning("EARLY WARNING: Voltage below 0.95 p.u.")
        else:
            st.success("NORMAL: Bus 53 voltage is within configured limits.")

        st.markdown("---")
        st.subheader("⚡ IEEE 118-Bus Voltage Monitoring")

        bus_data = pd.DataFrame({
            "Bus": list(result["bus_voltages"].keys()),
            "Voltage (p.u.)": list(result["bus_voltages"].values())
        })

        bus_data["Status"] = bus_data["Voltage (p.u.)"].apply(
            lambda v: (
                "VIOLATION" if v < 0.94
                else "WARNING" if v < 0.95
                else "NORMAL"
            )
        )

        total_warnings = (bus_data["Status"] == "WARNING").sum()
        total_violations = (bus_data["Status"] == "VIOLATION").sum()

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric("Total Buses", len(bus_data))
        metric2.metric("Warning Buses", int(total_warnings))
        metric3.metric("Violation Buses", int(total_violations))

        st.dataframe(
            bus_data.style.format({"Voltage (p.u.)": "{:.5f}"}),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error(
            "Power-flow simulation did not converge. "
            + result.get("error", "Check the selected scenario.")
        )

st.caption(
    "What-if results are calculated using Pandapower "
    "and represent simulated power-flow conditions."
)


# ==============================
# JETSON HARDWARE MONITOR
# ==============================

st.markdown("---")
st.subheader("🖥️ Jetson Hardware Monitor")


def get_thermal_temperature(sensor_name):

    thermal_path = Path("/sys/devices/virtual/thermal")

    for zone in thermal_path.glob("thermal_zone*"):
        try:
            sensor_type = (zone / "type").read_text().strip().lower()

            if sensor_name in sensor_type:
                temperature = float(
                    (zone / "temp").read_text().strip()
                ) / 1000.0

                return temperature

        except (OSError, ValueError):
            continue

    return None


psutil.cpu_percent(interval=None)


@st.fragment(run_every="5s")
def hardware_monitor():

    cpu_usage = psutil.cpu_percent(interval=None)
    memory = psutil.virtual_memory()

    cpu_temp = get_thermal_temperature("cpu")
    gpu_temp = get_thermal_temperature("gpu")

    hw1, hw2, hw3, hw4 = st.columns(4)

    hw1.metric("CPU Usage", f"{cpu_usage:.1f}%")

    hw2.metric(
        "RAM Usage",
        f"{memory.percent:.1f}%",
        f"{memory.used / (1024**3):.2f} GB used"
    )

    hw3.metric(
        "CPU Temperature",
        f"{cpu_temp:.1f} °C" if cpu_temp is not None else "N/A"
    )

    hw4.metric(
        "GPU Temperature",
        f"{gpu_temp:.1f} °C" if gpu_temp is not None else "N/A"
    )

    live_X = st.session_state.last_live_X

    if live_X is not None:

        start_time = time.perf_counter()

        model.predict(live_X, verbose=0)

        inference_time = (time.perf_counter() - start_time) * 1000

        st.markdown("### LSTM Inference Performance")

        st.metric(
            "Single-Sample Inference",
            f"{inference_time:.2f} ms"
        )

    st.caption(
        "Hardware readings refresh every 5 seconds. "
        "LSTM inference runs on the Jetson CPU in this dashboard."
    )


hardware_monitor()


# ==============================
# FOOTER
# ==============================

st.markdown("---")

st.caption(
    "SmartGrid Predictor | TensorFlow LSTM | "
    "Pandapower IEEE 118-Bus Simulation | CPU Inference"
)
