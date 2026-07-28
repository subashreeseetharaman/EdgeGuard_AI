"""
predict.py
----------
Loads the trained RandomForest model (and its scaler + label encoder)
and exposes a simple `predict_health()` function used by app.py to turn
a dict of raw sensor readings into:

    - a predicted maintenance status (Healthy / Warning / Critical)
    - class probabilities for each status
    - a list of maintenance recommendations (via utils.py)

This module also doubles as a small CLI: running it directly executes a
demo prediction on a hand-picked example so it can be sanity-checked
without needing to launch the full Streamlit app.
"""

import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from utils import FEATURE_ORDER, generate_recommendations, validate_input

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


class ModelNotTrainedError(Exception):
    """Raised when predict.py is used before train_model.py has been run."""
    pass


def _load_artifacts():
    """Load the persisted model, scaler and label encoder from disk."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
            and os.path.exists(ENCODER_PATH)):
        raise ModelNotTrainedError(
            "No trained model found in /models. Please run "
            "'python train_model.py' first to train and save the model."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder


# Load once at import time so Streamlit doesn't reload from disk on every
# interaction (app.py additionally wraps this with @st.cache_resource).
try:
    _model, _scaler, _encoder = _load_artifacts()
except ModelNotTrainedError:
    _model, _scaler, _encoder = None, None, None


def predict_health(values: Dict[str, float]) -> Dict:
    """Run the full predict pipeline on one set of sensor readings.

    Parameters
    ----------
    values : dict
        Mapping of feature_name -> numeric sensor reading. Must contain
        every key listed in utils.FEATURE_ORDER.

    Returns
    -------
    dict with keys:
        status       : bool, whether prediction succeeded
        errors       : list[str], validation errors (empty if status=True)
        prediction   : str, predicted maintenance status (if successful)
        probabilities: dict[str, float], probability per class
        recommendations: list[str], maintenance advice
    """
    # Step 1: validate input before touching the model at all
    is_valid, errors = validate_input(values)
    if not is_valid:
        return {
            "status": False,
            "errors": errors,
            "prediction": None,
            "probabilities": None,
            "recommendations": [],
        }

    if _model is None:
        return {
            "status": False,
            "errors": ["Model not trained yet. Run train_model.py first."],
            "prediction": None,
            "probabilities": None,
            "recommendations": [],
        }

    # Step 2: build a single-row DataFrame in the exact training feature order
    row = pd.DataFrame([[values[f] for f in FEATURE_ORDER]], columns=FEATURE_ORDER)

    # Step 3: scale using the *same* scaler fit during training
    row_scaled = _scaler.transform(row.values)

    # Step 4: predict class + probabilities
    pred_encoded = _model.predict(row_scaled)[0]
    pred_proba = _model.predict_proba(row_scaled)[0]

    pred_label = _encoder.inverse_transform([pred_encoded])[0]
    proba_dict = {
        cls: float(prob)
        for cls, prob in zip(_encoder.classes_, pred_proba)
    }

    # Step 5: generate human-readable maintenance recommendations
    recommendations = generate_recommendations(values, pred_label)

    return {
        "status": True,
        "errors": [],
        "prediction": pred_label,
        "probabilities": proba_dict,
        "recommendations": recommendations,
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Run predictions on an entire DataFrame of sensor readings at once.

    Used by the Streamlit dashboard's "batch CSV upload" mode. Any row
    that fails validation is still returned, with prediction='Invalid'
    and the specific error message attached.
    """
    predictions: List[str] = []
    confidences: List[float] = []
    error_msgs: List[str] = []

    for _, r in df.iterrows():
        values = {f: r[f] for f in FEATURE_ORDER if f in r}
        result = predict_health(values)
        if result["status"]:
            predictions.append(result["prediction"])
            confidences.append(max(result["probabilities"].values()))
            error_msgs.append("")
        else:
            predictions.append("Invalid")
            confidences.append(0.0)
            error_msgs.append("; ".join(result["errors"]))

    out = df.copy()
    out["predicted_status"] = predictions
    out["confidence"] = confidences
    out["validation_errors"] = error_msgs
    return out


if __name__ == "__main__":
    # Small CLI demo: predict on a sample "at-risk" vehicle reading
    demo_reading = {
        "engine_temperature": 112.0,
        "engine_rpm": 3200.0,
        "oil_pressure": 15.0,
        "battery_voltage": 11.5,
        "tire_pressure_avg": 26.0,
        "vibration_level": 7.2,
        "fuel_efficiency": 8.5,
        "mileage": 132000.0,
        "brake_pad_wear": 78.0,
        "coolant_level": 28.0,
        "speed": 62.0,
    }

    result = predict_health(demo_reading)
    print("Demo prediction result:")
    print(result)
