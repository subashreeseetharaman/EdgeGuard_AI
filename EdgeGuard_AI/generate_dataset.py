"""
generate_dataset.py
--------------------
One-time helper script used to synthesize the realistic vehicle sensor
dataset (vehicle_data.csv) shipped with this project.

The dataset simulates readings that would normally be captured by an
edge device / OBD-II dongle installed in a vehicle: engine temperature,
RPM, oil pressure, battery voltage, tire pressure, vibration, fuel
efficiency, mileage, brake pad wear, coolant level and speed.

A rule-based "ground truth" labelling function (with random noise) is
used to assign a maintenance_status label (Healthy / Warning / Critical)
to every row, mimicking how a real fleet-maintenance team would tag
historical failure records. This CSV is what train_model.py consumes.

Run this file directly to regenerate vehicle_data.csv:
    python generate_dataset.py
"""

import numpy as np
import pandas as pd

# Fixed seed -> reproducible dataset every time this script is run
np.random.seed(42)

# Number of synthetic sensor readings (rows) to generate
NUM_SAMPLES = 3000

# Number of distinct simulated vehicles in the fleet
NUM_VEHICLES = 25


def generate_vehicle_data(num_samples: int = NUM_SAMPLES) -> pd.DataFrame:
    """Generate a realistic synthetic vehicle sensor dataset.

    Each row represents one telemetry snapshot from an edge device
    mounted on a vehicle. Feature ranges are chosen to reflect typical
    real-world automotive sensor values.
    """

    vehicle_ids = [f"VH-{1000 + i}" for i in range(NUM_VEHICLES)]

    data = {
        # Randomly assign each reading to one of the fleet vehicles
        "vehicle_id": np.random.choice(vehicle_ids, num_samples),

        # Synthetic timestamps spread across the last 180 days
        "timestamp": pd.date_range(
            end=pd.Timestamp.today(), periods=num_samples, freq="min"
        ),

        # Engine coolant temperature in Celsius (normal ~80-95C)
        "engine_temperature": np.random.normal(90, 12, num_samples).clip(60, 140),

        # Engine speed in revolutions per minute (idle ~700-900, driving up to 4500)
        "engine_rpm": np.random.normal(2200, 700, num_samples).clip(600, 6000),

        # Oil pressure in psi (healthy range ~25-65 psi)
        "oil_pressure": np.random.normal(45, 12, num_samples).clip(5, 80),

        # Battery voltage in volts (healthy range ~12.4-14.7V while running)
        "battery_voltage": np.random.normal(13.2, 0.8, num_samples).clip(9.5, 15),

        # Average tire pressure across 4 tires in psi (healthy ~30-35 psi)
        "tire_pressure_avg": np.random.normal(32, 3.5, num_samples).clip(15, 45),

        # Vibration amplitude in mm/s (higher = worn bearings / misalignment)
        "vibration_level": np.abs(np.random.normal(2.5, 1.8, num_samples)).clip(0, 12),

        # Fuel efficiency in km/l (drops as engine health degrades)
        "fuel_efficiency": np.random.normal(14, 3, num_samples).clip(3, 25),

        # Total odometer mileage in km
        "mileage": np.random.uniform(500, 180000, num_samples),

        # Brake pad wear percentage (0 = new, 100 = fully worn)
        "brake_pad_wear": np.random.beta(2, 3, num_samples) * 100,

        # Coolant level percentage of reservoir capacity
        "coolant_level": np.random.normal(80, 15, num_samples).clip(10, 100),

        # Current speed in km/h at time of reading
        "speed": np.abs(np.random.normal(55, 30, num_samples)).clip(0, 160),
    }

    df = pd.DataFrame(data)

    # ------------------------------------------------------------------
    # Rule-based synthetic labelling: derive a numeric "risk score" from
    # sensor thresholds observed in real automotive maintenance guidelines,
    # then bucket it into Healthy / Warning / Critical with added noise
    # so the classification problem is realistic (not perfectly separable).
    # ------------------------------------------------------------------
    risk_score = np.zeros(num_samples)

    risk_score += np.where(df["engine_temperature"] > 105, 2.5, 0)
    risk_score += np.where(df["engine_temperature"] > 115, 2.0, 0)
    risk_score += np.where(df["oil_pressure"] < 20, 2.5, 0)
    risk_score += np.where(df["oil_pressure"] < 12, 2.0, 0)
    risk_score += np.where(df["battery_voltage"] < 11.8, 2.0, 0)
    risk_score += np.where(df["battery_voltage"] < 10.8, 1.5, 0)
    risk_score += np.where(df["tire_pressure_avg"] < 22, 1.5, 0)
    risk_score += np.where(df["vibration_level"] > 6, 2.0, 0)
    risk_score += np.where(df["vibration_level"] > 9, 1.5, 0)
    risk_score += np.where(df["fuel_efficiency"] < 7, 1.0, 0)
    risk_score += np.where(df["brake_pad_wear"] > 70, 2.5, 0)
    risk_score += np.where(df["brake_pad_wear"] > 85, 1.5, 0)
    risk_score += np.where(df["coolant_level"] < 30, 1.5, 0)
    risk_score += np.where(df["mileage"] > 120000, 1.0, 0)

    # Inject Gaussian noise so labels are not a deterministic function
    # of the rules above (keeps the ML problem non-trivial / realistic)
    risk_score += np.random.normal(0, 1.1, num_samples)

    conditions = [
        risk_score >= 4.5,
        (risk_score >= 2.2) & (risk_score < 4.5),
    ]
    choices = ["Critical", "Warning"]
    df["maintenance_status"] = np.select(conditions, choices, default="Healthy")

    # Round numeric sensor columns to realistic sensor precision
    round_map = {
        "engine_temperature": 1,
        "engine_rpm": 0,
        "oil_pressure": 1,
        "battery_voltage": 2,
        "tire_pressure_avg": 1,
        "vibration_level": 2,
        "fuel_efficiency": 2,
        "mileage": 1,
        "brake_pad_wear": 1,
        "coolant_level": 1,
        "speed": 1,
    }
    for col, decimals in round_map.items():
        df[col] = df[col].round(decimals)

    return df


if __name__ == "__main__":
    df = generate_vehicle_data()
    df.to_csv("vehicle_data.csv", index=False)
    print(f"Generated {len(df)} rows -> vehicle_data.csv")
    print(df["maintenance_status"].value_counts())
