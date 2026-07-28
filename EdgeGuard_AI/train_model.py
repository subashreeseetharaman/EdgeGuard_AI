"""
train_model.py
---------------
Trains the RandomForestClassifier that powers EdgeGuard AI's predictive
maintenance engine, using the synthetic sensor dataset in vehicle_data.csv.

Pipeline:
    1. Load and clean vehicle_data.csv
    2. Split into train/test sets (stratified on the target label)
    3. Scale numeric features with StandardScaler
    4. Train a RandomForestClassifier
    5. Evaluate with accuracy, classification report and confusion matrix
    6. Persist the trained model, scaler and feature importances to /models
       using joblib, so predict.py and app.py can load them without
       needing to retrain every time.

Run this file directly to (re)train the model:
    python train_model.py
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils import FEATURE_ORDER

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = "vehicle_data.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURE_IMPORTANCE_PATH = os.path.join(MODEL_DIR, "feature_importance.csv")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.txt")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the vehicle sensor dataset from disk."""
    df = pd.read_csv(path)

    # Basic cleaning: drop any rows with missing values in required columns
    required_cols = FEATURE_ORDER + ["maintenance_status"]
    df = df.dropna(subset=required_cols)

    return df


def train_and_save_model():
    """Train the RandomForest model end-to-end and persist all artifacts."""

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    df = load_data()
    print(f"  -> {len(df)} rows loaded")

    X = df[FEATURE_ORDER].values
    y_raw = df["maintenance_status"].values

    # Encode string labels (Healthy/Warning/Critical) -> integers 0/1/2
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    # Stratified split keeps class proportions consistent between
    # train and test sets, which matters since Critical is a minority class
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features so all sensors contribute proportionally (helps
    # some downstream analyses even though RandomForest itself is
    # scale-invariant; keeping this consistent with predict.py)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",   # compensate for Critical being rare
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    # --- Evaluation ----------------------------------------------------
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=label_encoder.classes_
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\nTest Accuracy: {acc:.4f}\n")
    print("Classification Report:\n", report)
    print("Confusion Matrix:\n", cm)

    # --- Feature importance ---------------------------------------------
    importances = pd.DataFrame({
        "feature": FEATURE_ORDER,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\nFeature Importances:\n", importances)

    # --- Persist artifacts ------------------------------------------------
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    importances.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    with open(METRICS_PATH, "w") as f:
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix (rows=actual, cols=predicted):\n")
        f.write(np.array2string(cm))
        f.write(f"\n\nClass order: {list(label_encoder.classes_)}\n")

    print(f"\nSaved model      -> {MODEL_PATH}")
    print(f"Saved scaler      -> {SCALER_PATH}")
    print(f"Saved encoder     -> {ENCODER_PATH}")
    print(f"Saved importances -> {FEATURE_IMPORTANCE_PATH}")
    print(f"Saved metrics     -> {METRICS_PATH}")


if __name__ == "__main__":
    train_and_save_model()
