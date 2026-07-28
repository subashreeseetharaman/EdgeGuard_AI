"""
app.py
------
EdgeGuard AI - Edge-Based Predictive Vehicle Health Monitoring System
Streamlit dashboard (main entry point).

This file wires together:
    - utils.py    : feature schema, validation, recommendation engine
    - predict.py  : trained RandomForest inference
    - Plotly      : interactive gauge / trend / importance charts

Three modes are supported from the sidebar:
    1. Single Vehicle Check  - manual sensor input -> instant prediction
    2. Fleet Dataset Explorer - explore the bundled vehicle_data.csv
    3. Batch CSV Prediction   - upload a CSV of readings -> bulk predictions

Run with:
    streamlit run app.py
"""

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predict import predict_batch, predict_health
from utils import (
    FEATURE_ORDER,
    FEATURE_SCHEMA,
    STATUS_COLORS,
    STATUS_ORDER,
    get_status_color,
    get_status_emoji,
)

# ---------------------------------------------------------------------------
# Page configuration - must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EdgeGuard AI | Vehicle Health Monitor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS - dark "edge-diagnostics" theme (navy/charcoal + cyan accent)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 10% 0%, #10202B 0%, #0B141C 45%, #080D12 100%);
        color: #E6EEF2;
    }

    /* Header banner */
    .eg-header {
        padding: 1.6rem 2rem;
        border-radius: 14px;
        background: linear-gradient(120deg, #0F2A33 0%, #113645 55%, #0B1F27 100%);
        border: 1px solid #1E4C58;
        box-shadow: 0 0 40px rgba(0, 217, 255, 0.08);
        margin-bottom: 1.4rem;
    }
    .eg-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #4DE8FF;
        letter-spacing: 0.5px;
        margin-bottom: 0.2rem;
    }
    .eg-subtitle {
        color: #9FC4CE;
        font-size: 0.95rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Metric / status cards */
    .eg-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(77, 232, 255, 0.18);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }

    .eg-status-badge {
        display: inline-block;
        padding: 0.45rem 1.1rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        font-size: 1.05rem;
        letter-spacing: 0.5px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0A1116;
        border-right: 1px solid #17303A;
    }

    /* Recommendation list */
    .eg-rec {
        background: rgba(255,255,255,0.035);
        border-left: 3px solid #4DE8FF;
        padding: 0.6rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }

    div[data-testid="stMetricValue"] {
        color: #4DE8FF;
        font-family: 'JetBrains Mono', monospace;
    }

    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data / helper loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_fleet_data() -> pd.DataFrame:
    """Load the bundled historical fleet dataset (cached across reruns)."""
    path = "vehicle_data.csv"
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["timestamp"])
        return df
    return pd.DataFrame()


def render_header():
    """Render the top banner / hero section."""
    st.markdown(
        """
        <div class="eg-header">
            <div class="eg-title">🚘 EdgeGuard AI</div>
            <div class="eg-subtitle">
                EDGE-BASED PREDICTIVE VEHICLE HEALTH MONITORING SYSTEM &nbsp;·&nbsp;
                Real-time diagnostics powered by on-device Random Forest inference
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_gauge(label: str, value: float, min_v: float, max_v: float, unit: str,
                  warn_thresh: float, crit_thresh: float, higher_is_worse: bool = True) -> go.Figure:
    """Build a Plotly gauge chart for a single sensor reading."""

    if higher_is_worse:
        steps = [
            {"range": [min_v, warn_thresh], "color": "#123B2E"},
            {"range": [warn_thresh, crit_thresh], "color": "#4A3B12"},
            {"range": [crit_thresh, max_v], "color": "#4A1414"},
        ]
    else:
        steps = [
            {"range": [min_v, crit_thresh], "color": "#4A1414"},
            {"range": [crit_thresh, warn_thresh], "color": "#4A3B12"},
            {"range": [warn_thresh, max_v], "color": "#123B2E"},
        ]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": f" {unit}", "font": {"color": "#E6EEF2", "size": 22}},
            title={"text": label, "font": {"color": "#9FC4CE", "size": 14}},
            gauge={
                "axis": {"range": [min_v, max_v], "tickcolor": "#4DE8FF"},
                "bar": {"color": "#4DE8FF", "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": steps,
            },
        )
    )
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E6EEF2"},
    )
    return fig


def render_recommendations(recs):
    """Render the recommendation list with card styling."""
    if not recs:
        st.info("No specific recommendations available.")
        return
    for r in recs:
        st.markdown(f'<div class="eg-rec">{r}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🧭 Navigation")
mode = st.sidebar.radio(
    "Select a mode",
    ["🔍 Single Vehicle Check", "📊 Fleet Dataset Explorer", "📁 Batch CSV Prediction"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **About EdgeGuard AI**

    A lightweight Random Forest model designed to run on
    resource-constrained edge devices (e.g. a Raspberry Pi / OBD-II
    gateway inside a vehicle), flagging maintenance issues before
    they cause breakdowns — without needing constant cloud connectivity.
    """
)
st.sidebar.markdown("---")
st.sidebar.caption("Model: RandomForestClassifier · scikit-learn")
st.sidebar.caption("Dashboard: Streamlit + Plotly")


# ===========================================================================
# MODE 1: Single Vehicle Check
# ===========================================================================
if mode == "🔍 Single Vehicle Check":
    render_header()

    st.subheader("🔧 Enter Live Sensor Readings")
    st.caption(
        "Values default to healthy ranges. Adjust the sliders to simulate "
        "a real-time edge-device reading and click **Analyze Vehicle Health**."
    )

    col1, col2, col3 = st.columns(3)
    input_values = {}
    columns = [col1, col2, col3]

    for i, (feature, schema) in enumerate(FEATURE_SCHEMA.items()):
        col = columns[i % 3]
        with col:
            input_values[feature] = st.slider(
                f"{schema['label']} ({schema['unit']})",
                min_value=float(schema["min"]),
                max_value=float(schema["max"]),
                value=float(schema["default"]),
                key=f"slider_{feature}",
            )

    analyze_clicked = st.button("⚡ Analyze Vehicle Health", type="primary", use_container_width=True)

    if analyze_clicked:
        result = predict_health(input_values)

        if not result["status"]:
            st.error("⚠️ Input validation failed:")
            for e in result["errors"]:
                st.write(f"- {e}")
        else:
            pred = result["prediction"]
            proba = result["probabilities"]
            color = get_status_color(pred)
            emoji = get_status_emoji(pred)

            st.markdown("---")
            top_col1, top_col2 = st.columns([1, 2])

            with top_col1:
                st.markdown(
                    f"""
                    <div class="eg-card" style="text-align:center;">
                        <div style="font-size:0.9rem;color:#9FC4CE;">PREDICTED STATUS</div>
                        <div class="eg-status-badge" style="background:{color}22; color:{color}; border:1px solid {color};">
                            {emoji} {pred.upper()}
                        </div>
                        <div style="margin-top:0.8rem; font-size:0.85rem; color:#9FC4CE;">
                            Confidence: {max(proba.values())*100:.1f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with top_col2:
                proba_df = pd.DataFrame({
                    "status": list(proba.keys()),
                    "probability": [v * 100 for v in proba.values()],
                })
                proba_df["status"] = pd.Categorical(proba_df["status"], STATUS_ORDER)
                proba_df = proba_df.sort_values("status")

                fig_bar = px.bar(
                    proba_df, x="probability", y="status", orientation="h",
                    color="status", color_discrete_map=STATUS_COLORS,
                    text=proba_df["probability"].map(lambda x: f"{x:.1f}%"),
                    labels={"probability": "Probability (%)", "status": ""},
                )
                fig_bar.update_layout(
                    showlegend=False, height=220,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#E6EEF2"},
                    xaxis=dict(range=[0, 100], gridcolor="#1E4C58"),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # --- Sensor gauges ---------------------------------------------
            st.markdown("### 📟 Sensor Readouts")
            g1, g2, g3, g4 = st.columns(4)
            with g1:
                st.plotly_chart(render_gauge(
                    "Engine Temp", input_values["engine_temperature"], 40, 150, "°C", 105, 115),
                    use_container_width=True)
            with g2:
                st.plotly_chart(render_gauge(
                    "Oil Pressure", input_values["oil_pressure"], 0, 100, "psi", 20, 12, higher_is_worse=False),
                    use_container_width=True)
            with g3:
                st.plotly_chart(render_gauge(
                    "Battery Voltage", input_values["battery_voltage"], 8, 16, "V", 11.8, 10.8, higher_is_worse=False),
                    use_container_width=True)
            with g4:
                st.plotly_chart(render_gauge(
                    "Brake Wear", input_values["brake_pad_wear"], 0, 100, "%", 70, 85),
                    use_container_width=True)

            # --- Recommendations ---------------------------------------------
            st.markdown("### 🛠️ Maintenance Recommendations")
            render_recommendations(result["recommendations"])


# ===========================================================================
# MODE 2: Fleet Dataset Explorer
# ===========================================================================
elif mode == "📊 Fleet Dataset Explorer":
    render_header()
    df = load_fleet_data()

    if df.empty:
        st.error("vehicle_data.csv not found in the project root.")
    else:
        st.subheader("📊 Fleet-Wide Historical Sensor Data")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records", f"{len(df):,}")
        m2.metric("Vehicles Tracked", df["vehicle_id"].nunique())
        m3.metric("Critical Readings", int((df["maintenance_status"] == "Critical").sum()))
        m4.metric("Avg. Fuel Efficiency", f"{df['fuel_efficiency'].mean():.1f} km/l")

        st.markdown("---")
        c1, c2 = st.columns(2)

        with c1:
            status_counts = df["maintenance_status"].value_counts().reindex(STATUS_ORDER)
            fig_pie = px.pie(
                names=status_counts.index, values=status_counts.values,
                color=status_counts.index, color_discrete_map=STATUS_COLORS,
                title="Fleet Health Distribution", hole=0.45,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E6EEF2"},
                legend=dict(orientation="h", yanchor="bottom", y=-0.15),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            fig_scatter = px.scatter(
                df.sample(min(800, len(df)), random_state=1),
                x="mileage", y="brake_pad_wear", color="maintenance_status",
                color_discrete_map=STATUS_COLORS,
                title="Brake Wear vs. Mileage",
                labels={"mileage": "Mileage (km)", "brake_pad_wear": "Brake Pad Wear (%)"},
                opacity=0.7,
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E6EEF2"},
                xaxis=dict(gridcolor="#1E4C58"), yaxis=dict(gridcolor="#1E4C58"),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("### 🌡️ Engine Temperature Trend Over Time (sample)")
        sample_vehicle = st.selectbox("Choose a vehicle to inspect", sorted(df["vehicle_id"].unique()))
        vdf = df[df["vehicle_id"] == sample_vehicle].sort_values("timestamp")
        fig_line = px.line(
            vdf, x="timestamp", y="engine_temperature", markers=True,
            title=f"Engine Temperature Trend — {sample_vehicle}",
            labels={"timestamp": "Time", "engine_temperature": "Engine Temp (°C)"},
        )
        fig_line.add_hline(y=105, line_dash="dash", line_color="#F39C12", annotation_text="Warning")
        fig_line.add_hline(y=115, line_dash="dash", line_color="#E74C3C", annotation_text="Critical")
        fig_line.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#E6EEF2"},
            xaxis=dict(gridcolor="#1E4C58"), yaxis=dict(gridcolor="#1E4C58"),
        )
        st.plotly_chart(fig_line, use_container_width=True)

        # --- Feature importance (if model has been trained) -----------------
        fi_path = os.path.join("models", "feature_importance.csv")
        if os.path.exists(fi_path):
            st.markdown("### 🌳 What Drives the Model's Predictions?")
            fi_df = pd.read_csv(fi_path).sort_values("importance", ascending=True)
            fig_imp = px.bar(
                fi_df, x="importance", y="feature", orientation="h",
                title="Random Forest Feature Importance",
                labels={"importance": "Importance", "feature": "Sensor"},
                color="importance", color_continuous_scale="Tealgrn",
            )
            fig_imp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E6EEF2"}, coloraxis_showscale=False,
                xaxis=dict(gridcolor="#1E4C58"),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with st.expander("🔍 View Raw Dataset"):
            st.dataframe(df, use_container_width=True)


# ===========================================================================
# MODE 3: Batch CSV Prediction
# ===========================================================================
elif mode == "📁 Batch CSV Prediction":
    render_header()
    st.subheader("📁 Upload a CSV for Bulk Predictions")
    st.caption(
        "The CSV must contain the following columns: "
        + ", ".join(FEATURE_ORDER)
    )

    template_df = pd.DataFrame([{f: FEATURE_SCHEMA[f]["default"] for f in FEATURE_ORDER}])
    st.download_button(
        "⬇️ Download CSV Template",
        data=template_df.to_csv(index=False),
        file_name="edgeguard_input_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload sensor readings CSV", type=["csv"])

    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV file: {e}")
            input_df = None

        if input_df is not None:
            missing_cols = [f for f in FEATURE_ORDER if f not in input_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
            else:
                with st.spinner("Running batch predictions..."):
                    result_df = predict_batch(input_df)

                st.success(f"Processed {len(result_df)} rows.")

                m1, m2, m3 = st.columns(3)
                m1.metric("Healthy", int((result_df["predicted_status"] == "Healthy").sum()))
                m2.metric("Warning", int((result_df["predicted_status"] == "Warning").sum()))
                m3.metric("Critical", int((result_df["predicted_status"] == "Critical").sum()))

                fig = px.histogram(
                    result_df, x="predicted_status", color="predicted_status",
                    color_discrete_map=STATUS_COLORS,
                    category_orders={"predicted_status": STATUS_ORDER + ["Invalid"]},
                    title="Batch Prediction Summary",
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#E6EEF2"}, showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(result_df, use_container_width=True)

                st.download_button(
                    "⬇️ Download Predictions as CSV",
                    data=result_df.to_csv(index=False),
                    file_name="edgeguard_predictions.csv",
                    mime="text/csv",
                )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "EdgeGuard AI © 2026 · Built for Edge AI predictive maintenance hackathon submission · "
    "Model runs fully offline / on-device — no cloud dependency required."
)
