# 🚘 EdgeGuard AI
### Edge-Based Predictive Vehicle Health Monitoring System

**Subtopic:** Edge AI for Vehicle Health and Predictive Maintenance

EdgeGuard AI is a lightweight, fully offline-capable machine learning system
that predicts a vehicle's maintenance status — **Healthy**, **Warning**, or
**Critical** — from live sensor telemetry (engine temperature, oil pressure,
battery voltage, tire pressure, vibration, brake wear, and more). It is
designed around the constraints of **edge deployment**: a small
`RandomForestClassifier` model (a few hundred KB once pickled) that can run
directly on a Raspberry Pi, an in-vehicle OBD-II gateway, or any
resource-constrained embedded device — with **no cloud connection or
internet access required for inference**.

---

## ✨ Key Features

- **Random Forest ML model** trained on realistic synthetic vehicle sensor
  data (11 features, 3-class classification).
- **Interactive Streamlit dashboard** with a dark "edge-diagnostics" theme.
- **Live Plotly gauges & charts** — sensor gauges, class probability bars,
  fleet health distribution, brake-wear vs. mileage scatter plots, engine
  temperature time-series, and feature importance charts.
- **Rule-based maintenance recommendation engine** that turns raw sensor
  values + the model's prediction into specific, actionable advice
  (e.g. *"Oil pressure below normal — schedule an oil & filter change soon"*).
- **Robust input validation** — every reading is checked against realistic
  sensor ranges before it ever reaches the model, with clear error messages.
- **Three usage modes:**
  1. **Single Vehicle Check** — manually adjust sliders to simulate a live
     edge-device reading and get an instant prediction.
  2. **Fleet Dataset Explorer** — explore the bundled historical dataset with
     interactive charts.
  3. **Batch CSV Prediction** — upload a CSV of many readings and download
     bulk predictions.
- **Fully offline** — once trained, `predict.py` needs no internet access,
  making it suitable for genuine edge/embedded deployment.

---

## 📁 Project Folder Structure

```
EdgeGuard_AI/
│
├── app.py                     # Streamlit dashboard (main entry point)
├── train_model.py             # Trains & saves the RandomForest model
├── predict.py                 # Loads model + runs inference/validation
├── utils.py                   # Feature schema, validation, recommendations
├── generate_dataset.py        # Script used to synthesize vehicle_data.csv
├── vehicle_data.csv           # Synthetic vehicle sensor dataset (3000 rows)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── Project_Report.pdf         # Full hackathon project report
│
├── models/                    # Trained model artifacts (already included)
│   ├── rf_model.pkl           # Trained RandomForestClassifier
│   ├── scaler.pkl             # Fitted StandardScaler
│   ├── label_encoder.pkl      # Fitted LabelEncoder for status labels
│   ├── feature_importance.csv # Feature importance ranking
│   └── metrics.txt            # Accuracy / classification report
│
└── assets/                    # (reserved for screenshots / diagrams)
```

---

## 🧠 How It Works (Architecture)

```
  ┌────────────────────┐      ┌──────────────────┐      ┌────────────────────┐
  │  Vehicle Sensors /  │ ---> │  utils.py         │ ---> │  predict.py         │
  │  OBD-II / Edge      │      │  validate_input() │      │  RandomForest       │
  │  Device Telemetry   │      │                    │      │  inference           │
  └────────────────────┘      └──────────────────┘      └─────────┬──────────┘
                                                                    │
                                                                    v
                                                        ┌────────────────────┐
                                                        │  utils.py           │
                                                        │  generate_          │
                                                        │  recommendations()  │
                                                        └─────────┬──────────┘
                                                                    │
                                                                    v
                                                        ┌────────────────────┐
                                                        │  app.py             │
                                                        │  Streamlit + Plotly │
                                                        │  Dashboard          │
                                                        └────────────────────┘
```

1. **Data ingestion** — sensor values arrive as slider input, a batch CSV
   upload, or historical fleet data.
2. **Validation** (`utils.validate_input`) — every value is range-checked
   against `FEATURE_SCHEMA` before touching the model.
3. **Inference** (`predict.predict_health`) — the value vector is scaled
   with the same `StandardScaler` used at training time, then passed to the
   trained `RandomForestClassifier`.
4. **Recommendation engine** (`utils.generate_recommendations`) — combines
   the model's predicted class with individual sensor thresholds to produce
   specific, human-readable maintenance advice.
5. **Dashboard** (`app.py`) — renders gauges, probability bars, and
   recommendations in a polished Streamlit UI.

---

## 🛠️ What To Download / Install

You only need **Python 3.9+** and the packages in `requirements.txt`.
No GPU, no external API keys, no internet access required after setup.

### 1. Download the project
Download and unzip the `EdgeGuard_AI` project folder (or clone it if using
Git) so you have a local copy with the structure shown above.

### 2. Install dependencies
From inside the `EdgeGuard_AI/` folder, run:

```bash
pip install -r requirements.txt
```

This installs:
| Package | Purpose |
|---|---|
| `streamlit` | Web dashboard framework |
| `pandas` | Data loading & manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | RandomForestClassifier, scaling, metrics |
| `plotly` | Interactive charts (gauges, bar, scatter, line) |
| `joblib` | Saving/loading the trained model |

### 3. (Re)train the model
The trained model files are already generated for you inside `models/`, but
if you'd like to retrain from scratch:

```bash
python train_model.py
```

This reads `vehicle_data.csv`, trains the RandomForest, prints accuracy /
classification report / confusion matrix, and saves the model, scaler and
label encoder into `models/`.

### 4. Run the dashboard

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) —
open it in your browser to use the dashboard.

### 5. (Optional) Run a quick CLI prediction sanity check

```bash
python predict.py
```

This runs a single demo prediction on a hand-picked "at-risk" vehicle
reading and prints the result to the terminal.

---

## 📊 Dataset Description

`vehicle_data.csv` contains **3,000 synthetic sensor readings** across a
simulated fleet of 25 vehicles. Each row represents one telemetry snapshot:

| Column | Description | Unit |
|---|---|---|
| `vehicle_id` | Simulated fleet vehicle identifier | — |
| `timestamp` | Reading timestamp | datetime |
| `engine_temperature` | Engine coolant temperature | °C |
| `engine_rpm` | Engine speed | rpm |
| `oil_pressure` | Engine oil pressure | psi |
| `battery_voltage` | Battery/alternator voltage | V |
| `tire_pressure_avg` | Average tire pressure (4 tires) | psi |
| `vibration_level` | Vibration amplitude (bearings/suspension) | mm/s |
| `fuel_efficiency` | Fuel consumption efficiency | km/l |
| `mileage` | Total odometer mileage | km |
| `brake_pad_wear` | Brake pad wear percentage | % |
| `coolant_level` | Coolant reservoir level | % |
| `speed` | Current vehicle speed | km/h |
| `maintenance_status` | **Target label**: Healthy / Warning / Critical | — |

The dataset was synthesized using `generate_dataset.py`, which combines
realistic sensor distributions with a rule-based risk-scoring function
(plus injected noise) to assign ground-truth labels — mimicking how a real
fleet-maintenance team would tag historical failure records.

---

## 🌳 Model Details

- **Algorithm:** `RandomForestClassifier` (scikit-learn)
- **Hyperparameters:** 300 trees, max depth 14, `class_weight="balanced"`
  (to compensate for the Critical class being naturally rare)
- **Preprocessing:** `StandardScaler` on all 11 numeric features
- **Train/test split:** 80/20, stratified on the target label
- **Typical performance:** ~85% overall test accuracy, with strong recall on
  the Healthy class and meaningful precision/recall on Warning and Critical
  despite class imbalance (see `models/metrics.txt` after training)
- **Why Random Forest for the edge?** It is fast at inference time
  (microseconds per prediction), has a tiny memory footprint once pickled,
  requires no GPU, and is inherently robust to noisy/missing sensor data —
  all important properties for an embedded/edge deployment target.

---

## 🩺 Maintenance Recommendation Engine

Beyond the 3-class prediction, `utils.generate_recommendations()` inspects
each individual sensor value against domain-informed thresholds (e.g. oil
pressure below 12 psi, brake wear above 85%) to generate specific,
prioritized maintenance advice — so the output is never just a label, but
an actionable next step for a driver or fleet manager.

---

## 🚀 Future Enhancements

- Deploy the trained model as a `TensorFlow Lite` / `ONNX` model for true
  microcontroller-class edge deployment.
- Add real OBD-II / CAN-bus live data ingestion.
- Time-series anomaly detection (LSTM/Isolation Forest) for early drift
  detection ahead of the current point-in-time classifier.
- Push notifications / SMS alerts on Critical predictions.

---

## 👩‍💻 Author

Built as a hackathon project on the subtopic **"Edge AI for Vehicle Health
and Predictive Maintenance."**
