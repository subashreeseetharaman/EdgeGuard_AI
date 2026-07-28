"""
utils.py
--------
Shared helper functions used across the EdgeGuard AI project:

1. FEATURE_SCHEMA       - single source of truth describing every model
                           input feature (label, unit, safe/valid range).
2. validate_input()     - validates a dict of raw sensor readings before
                           they are ever passed to the ML model, so the
                           dashboard never crashes on bad / missing data.
3. generate_recommendations() - rule-based "expert system" that converts
                           raw sensor values + predicted class into
                           human-readable maintenance recommendations.
4. get_risk_color() / get_status_emoji() - small UI helper functions used
                           by the Streamlit dashboard for consistent styling.

Keeping all of this logic in one module means train_model.py, predict.py
and app.py all agree on the same feature list, ranges and messaging.
"""

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Feature schema: the exact ordered list of features the model was trained
# on, along with a human label, unit, and a realistic valid input range used
# for input validation in the Streamlit UI.
# ---------------------------------------------------------------------------
FEATURE_SCHEMA = {
    "engine_temperature": {
        "label": "Engine Temperature",
        "unit": "°C",
        "min": 40.0,
        "max": 150.0,
        "default": 90.0,
    },
    "engine_rpm": {
        "label": "Engine RPM",
        "unit": "rpm",
        "min": 500.0,
        "max": 7000.0,
        "default": 2200.0,
    },
    "oil_pressure": {
        "label": "Oil Pressure",
        "unit": "psi",
        "min": 0.0,
        "max": 100.0,
        "default": 45.0,
    },
    "battery_voltage": {
        "label": "Battery Voltage",
        "unit": "V",
        "min": 8.0,
        "max": 16.0,
        "default": 13.2,
    },
    "tire_pressure_avg": {
        "label": "Avg. Tire Pressure",
        "unit": "psi",
        "min": 10.0,
        "max": 50.0,
        "default": 32.0,
    },
    "vibration_level": {
        "label": "Vibration Level",
        "unit": "mm/s",
        "min": 0.0,
        "max": 15.0,
        "default": 2.5,
    },
    "fuel_efficiency": {
        "label": "Fuel Efficiency",
        "unit": "km/l",
        "min": 1.0,
        "max": 30.0,
        "default": 14.0,
    },
    "mileage": {
        "label": "Odometer Mileage",
        "unit": "km",
        "min": 0.0,
        "max": 500000.0,
        "default": 45000.0,
    },
    "brake_pad_wear": {
        "label": "Brake Pad Wear",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "default": 30.0,
    },
    "coolant_level": {
        "label": "Coolant Level",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "default": 80.0,
    },
    "speed": {
        "label": "Current Speed",
        "unit": "km/h",
        "min": 0.0,
        "max": 220.0,
        "default": 50.0,
    },
}

# Ordered feature list (must match the order used during model training)
FEATURE_ORDER: List[str] = list(FEATURE_SCHEMA.keys())

# Target label ordering (also used to keep chart colors consistent)
STATUS_ORDER = ["Healthy", "Warning", "Critical"]

STATUS_COLORS = {
    "Healthy": "#2ECC71",   # green
    "Warning": "#F39C12",   # amber
    "Critical": "#E74C3C",  # red
}

STATUS_EMOJI = {
    "Healthy": "✅",
    "Warning": "⚠️",
    "Critical": "🚨",
}


def validate_input(values: Dict[str, float]) -> Tuple[bool, List[str]]:
    """Validate a dict of raw sensor readings against FEATURE_SCHEMA.

    Parameters
    ----------
    values : dict
        Mapping of feature_name -> numeric value, e.g. as collected from
        Streamlit sliders/number inputs or an uploaded CSV row.

    Returns
    -------
    (is_valid, errors) : tuple(bool, list[str])
        is_valid is True only if every required feature is present, is a
        real number, and falls inside its allowed [min, max] range.
        errors contains one human-readable message per problem found.
    """
    errors: List[str] = []

    for feature, schema in FEATURE_SCHEMA.items():
        if feature not in values or values[feature] is None:
            errors.append(f"Missing value for '{schema['label']}'.")
            continue

        try:
            val = float(values[feature])
        except (TypeError, ValueError):
            errors.append(f"'{schema['label']}' must be a number.")
            continue

        if val < schema["min"] or val > schema["max"]:
            errors.append(
                f"'{schema['label']}' = {val}{schema['unit']} is out of the "
                f"realistic sensor range ({schema['min']}-{schema['max']}"
                f"{schema['unit']})."
            )

    return (len(errors) == 0), errors


def generate_recommendations(values: Dict[str, float], predicted_status: str) -> List[str]:
    """Produce a prioritized list of maintenance recommendations.

    Combines the overall predicted health status with individual sensor
    thresholds so the user gets specific, actionable guidance rather than
    just a single generic label.
    """
    recs: List[str] = []

    engine_temp = values.get("engine_temperature", 0)
    oil_pressure = values.get("oil_pressure", 0)
    battery_voltage = values.get("battery_voltage", 0)
    tire_pressure = values.get("tire_pressure_avg", 0)
    vibration = values.get("vibration_level", 0)
    fuel_eff = values.get("fuel_efficiency", 0)
    brake_wear = values.get("brake_pad_wear", 0)
    coolant = values.get("coolant_level", 0)
    mileage = values.get("mileage", 0)

    # --- Individual sensor-level checks -----------------------------------
    if engine_temp > 115:
        recs.append("🔥 Engine temperature critically high — pull over safely and let the engine cool before continuing.")
    elif engine_temp > 105:
        recs.append("🌡️ Engine running hot — check coolant level and radiator fan within the next 1-2 days.")

    if oil_pressure < 12:
        recs.append("🛢️ Oil pressure dangerously low — stop the vehicle and check oil level immediately (risk of engine seizure).")
    elif oil_pressure < 20:
        recs.append("🛢️ Oil pressure below normal — schedule an oil & filter change soon.")

    if battery_voltage < 10.8:
        recs.append("🔋 Battery voltage critically low — battery or alternator likely failing, replace/inspect immediately.")
    elif battery_voltage < 11.8:
        recs.append("🔋 Battery voltage slightly low — have the battery and charging system tested.")

    if tire_pressure < 22:
        recs.append("🛞 Tire pressure very low — inflate tires immediately to avoid blowout risk.")
    elif tire_pressure < 28:
        recs.append("🛞 Tire pressure below recommended level — top up at the next fuel stop.")

    if vibration > 9:
        recs.append("📳 Severe vibration detected — inspect wheel bearings, suspension and drivetrain urgently.")
    elif vibration > 6:
        recs.append("📳 Elevated vibration — schedule a suspension/wheel-balance inspection.")

    if brake_wear > 85:
        recs.append("🛑 Brake pads critically worn — replace brake pads before next trip.")
    elif brake_wear > 70:
        recs.append("🛑 Brake pads wearing down — plan a brake pad replacement within 2-3 weeks.")

    if coolant < 20:
        recs.append("💧 Coolant level critically low — top up coolant and check for leaks immediately.")
    elif coolant < 35:
        recs.append("💧 Coolant level low — top up soon and monitor for leaks.")

    if fuel_eff < 7:
        recs.append("⛽ Fuel efficiency significantly below normal — check air filter, spark plugs and fuel injectors.")

    if mileage > 150000:
        recs.append("🔧 High-mileage vehicle — recommend a full multi-point preventive maintenance inspection.")

    # --- Overall status fallback message -----------------------------------
    if predicted_status == "Healthy" and not recs:
        recs.append("✅ All monitored systems are within healthy operating ranges. Continue routine maintenance schedule.")
    elif predicted_status == "Warning" and not recs:
        recs.append("⚠️ Model predicts an emerging issue. Schedule a general inspection within the next 1-2 weeks.")
    elif predicted_status == "Critical" and not recs:
        recs.append("🚨 Model predicts a critical failure risk. Book an immediate inspection at a service center.")

    return recs


def get_status_color(status: str) -> str:
    """Return the hex color associated with a maintenance status."""
    return STATUS_COLORS.get(status, "#95A5A6")


def get_status_emoji(status: str) -> str:
    """Return an emoji icon associated with a maintenance status."""
    return STATUS_EMOJI.get(status, "❔")
