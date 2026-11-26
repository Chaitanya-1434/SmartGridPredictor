# Smart Grid Power Distribution Predictor

**Edge-Based Voltage Monitoring and Forecasting Using LSTM Networks on NVIDIA Jetson Orin Nano**

An edge-based smart grid monitoring and forecasting system that uses the IEEE 118-bus benchmark network, Pandapower power-flow simulations, and Long Short-Term Memory (LSTM) neural networks to predict voltage fluctuations and identify potential voltage instability conditions.

The system runs on an NVIDIA Jetson Orin Nano and provides an interactive Streamlit dashboard for live simulated voltage monitoring, forecasting, what-if load analysis, and hardware resource monitoring.

## Project Overview

Voltage instability is an important concern in electrical power distribution networks. Monitoring voltage behaviour and identifying potential deviations can help demonstrate how predictive models may support grid monitoring systems.

This project combines power-system simulation with machine learning to:

- Simulate an IEEE 118-bus electrical network.
- Generate hourly voltage magnitude and phase-angle observations.
- Train an LSTM model to forecast Bus 53 voltage.
- Compare predicted voltage against subsequent simulated observations.
- Identify early-warning conditions using configurable voltage thresholds.
- Perform what-if load simulations.
- Monitor Jetson CPU, memory, temperature, and inference performance.

**Important:** This is a software-based simulation and forecasting project. It does not directly measure the electrical voltage of the Jetson or a physical power grid.

## System Architecture

```text
          IEEE 118-Bus Network
                  |
                  v
        Pandapower Simulation
                  |
                  v
         Synthetic Time-Series
                  |
                  v
          Data Preprocessing
                  |
                  v
          24-Hour Sequences
                  |
                  v
           LSTM Training
                  |
                  v
          Trained LSTM Model
                  |
                  v
       Live Voltage Forecasting
                  |
           +------+------+
           |             |
           v             v
     Actual Voltage   Predicted Voltage
      Simulation       LSTM Model
           |             |
           +------+------+
                  |
                  v
          Streamlit Dashboard
                  |
        +---------+----------+
        |                    |
        v                    v
   Early Warnings       Hardware Monitor
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandapower | IEEE 118-bus power-system simulation |
| TensorFlow / Keras | LSTM model development |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | Data scaling and evaluation metrics |
| Plotly | Interactive dashboard graphs |
| Streamlit | Web-based monitoring dashboard |
| Joblib | Saving preprocessing objects |
| NVIDIA Jetson Orin Nano | Edge deployment platform |

## Dataset Generation

The IEEE 118-bus benchmark network is simulated using Pandapower.

The simulation generates 500 hourly observations by varying the network load using daily, seasonal, and smoothed random factors.

Each observation contains:

- Load factor
- Voltage magnitude for all 118 buses
- Voltage phase angle for all 118 buses

**Dataset specifications:**

| Parameter | Value |
|---|---|
| Network | IEEE 118-bus |
| Observations | 500 |
| Features | 238 columns |
| Target bus | Bus 53 |
| Sampling interval | One simulated hour |
| Dataset format | CSV |

The generated dataset is stored in:

`dataset/ieee118_grid_timeseries.csv`

These are simulated observations, not measurements collected from an actual electricity grid.

## Why Bus 53?

Voltage behaviour across all 118 buses was analysed using:

- Standard deviation
- Voltage range
- Number of readings below 0.95 p.u.
- Number of readings below 0.94 p.u.

Bus 53 ranked:

| Metric | Bus 53 Ranking |
|---|---:|
| Voltage variability | 12 / 118 |
| Voltage range | 12 / 118 |
| Readings below 0.95 p.u. | 2 / 118 |
| Readings below 0.94 p.u. | 1 / 118 |

Based on these simulation results, Bus 53 was selected as the target for voltage forecasting and early-warning demonstration.

## LSTM Forecasting Model

The project uses an LSTM neural network to learn temporal patterns in voltage behaviour.

**Input features:**
- Load factor
- Bus 53 voltage magnitude
- Bus 53 voltage phase angle

**Model configuration:**

| Parameter | Configuration |
|---|---|
| Model | LSTM |
| Lookback window | 24 observations |
| Prediction target | Next-step Bus 53 voltage |
| Training split | 80% |
| Testing split | 20% |
| Scaling | MinMaxScaler |
| Split strategy | Chronological |

The model uses the previous 24 simulated hourly observations to forecast the voltage magnitude for the next simulated hour.

The scaler is fitted using training data only to avoid data leakage.

## Model Evaluation

The LSTM was compared against a persistence baseline, which predicts that the next voltage will remain equal to the most recently observed voltage.

**Test-set results:**

| Metric | LSTM | Persistence Baseline |
|---|---:|---:|
| MAE | 0.000160 p.u. | 0.000534 p.u. |
| RMSE | 0.000172 p.u. | 0.000590 p.u. |
| R² | 0.994994 | 0.940933 |

The LSTM achieved approximately 70% lower MAE than the persistence baseline on the test dataset.

### Early-Warning Evaluation

The project uses the following configurable voltage thresholds:

- Warning threshold: 0.95 p.u.
- Operating-limit threshold: 0.94 p.u.

Test-set warning classification results:

| Metric | Result |
|---|---:|
| True Positives | 77 |
| False Positives | 0 |
| False Negatives | 3 |
| True Negatives | 20 |
| Precision | 1.0000 |
| Recall | 0.9625 |
| F1 Score | 0.9809 |
| Accuracy | 0.9700 |

These results evaluate threshold classification on the simulated test observations. They should not be interpreted as real-world grid performance.

## Dashboard Features

### 1. Live Grid Simulation and Forecasting

- Continuously generates new simulated grid observations.
- Uses the latest 24 observations for LSTM forecasting.
- Compares predicted voltage with the subsequent Pandapower simulation result.
- Displays actual and predicted voltage on a live graph.
- Shows voltage warning and violation status.

The dashboard refreshes every 5 seconds. Each refresh represents one simulated hourly step, not five seconds of real electrical-grid time.

### 2. What-If Load Simulation

Allows users to modify grid demand and observe the resulting voltage behaviour.

- Adjustable load demand.
- Adjustable load disturbance.
- Fresh IEEE 118-bus power-flow simulation.
- Bus 53 voltage and phase-angle monitoring.
- Voltage status indicators.
- Voltage information across all 118 buses.

### 3. Jetson Hardware Monitoring

Displays edge-device resource information:

- CPU utilisation
- RAM utilisation
- Jetson temperature
- Model inference latency

The current dashboard performs TensorFlow inference using the CPU, with GPU visibility disabled.

## Forecast Visualization

The historical test-set forecast comparison is available below.

![Voltage Forecast](outputs/voltage_forecast.png)

## Project Structure

```text
SmartGridPredictor/
│
├── dataset/
│   └── ieee118_grid_timeseries.csv
│
├── models/
│   ├── scaler.pkl
│   └── voltage_lstm.keras
│
├── outputs/
│   └── voltage_forecast.png
│
├── src/
│   ├── dashboard.py
│   ├── generate_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── plot_forecast.py
│   ├── scenario_simulation.py
│   └── scenario_forecast.py
│
├── .gitignore
└── README.md
```

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/Chaitanya-1434/SmartGridPredictor.git

cd SmartGridPredictor
```

### 2. Create a Python environment

Python 3.12 is recommended for the tested Jetson setup.

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install "numpy<2" "scipy==1.15.3" pandas scikit-learn joblib pandapower numba streamlit plotly psutil "pyarrow==19.0.1"
```

Install a TensorFlow version compatible with your platform. On the Jetson Orin Nano, use a Jetson-compatible TensorFlow build rather than assuming the standard desktop pip package will work.

### 4. Generate the dataset

```bash
python src/generate_data.py
```

### 5. Prepare the training data

```bash
python src/prepare_data.py
```

### 6. Train the LSTM model

```bash
python src/train_model.py
```

### 7. Evaluate the model

```bash
python src/evaluate_model.py
```

### 8. Generate the forecast visualization

```bash
python src/plot_forecast.py
```

### 9. Launch the dashboard

```bash
streamlit run src/dashboard.py
```

Open the Streamlit URL displayed in the terminal.

The repository already includes the trained model, scaler, dataset, and forecast visualization, so users who only want to run the dashboard do not need to retrain the model.

## Limitations

- The project uses simulated IEEE 118-bus data rather than real-time utility measurements.
- The generated dataset contains 500 simulated hourly observations.
- Forecasting focuses on Bus 53 rather than independently training models for all 118 buses.
- The live simulation advances one simulated hour every five seconds for demonstration purposes.
- The model's reported performance applies to the generated dataset and should not be generalized to actual power grids.
- The current Jetson dashboard uses CPU-based inference.
- The system does not directly measure physical grid voltage or detect real-world electrical faults.

## Future Improvements

- Integrate real-time PMU or SCADA measurements.
- Extend forecasting to multiple buses.
- Investigate longer-term voltage forecasting.
- Explore adaptive warning thresholds.
- Optimise inference for Jetson GPU acceleration.
- Implement Docker-based deployment.
- Evaluate performance using real-world grid datasets.

## Hardware Platform

**NVIDIA Jetson Orin Nano 8GB**

The project demonstrates a software-based edge computing workflow on an embedded AI development platform, combining power-system simulation, time-series forecasting, and hardware resource monitoring.

## Author

**Chaitanya**

GitHub: [Chaitanya-1434](https://github.com/Chaitanya-1434)

Project Repository: [SmartGridPredictor](https://github.com/Chaitanya-1434/SmartGridPredictor)
