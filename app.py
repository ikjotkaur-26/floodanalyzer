"""
app.py
------
Streamlit dashboard for the Flood Analyzer project.

Run with:
    streamlit run app.py

Make sure you have already trained the model once with:
    python src/train_model.py
so that the files inside models/ exist.
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_preprocessing import ALL_FEATURES, load_data, clean_data  # noqa: E402
from predict import load_artifacts, predict_flood, risk_level_from_probability  # noqa: E402


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Flood Analyzer", page_icon="🌊", layout="wide")

st.title("🌊 Flood Analyzer")
st.caption(
    "An ML-based tool that estimates flood risk for a locality based on "
    "rainfall, river level, elevation and other conditions. "
    "**This is a risk prediction, not a guaranteed flood warning.**"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "flood_data.csv")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def get_dataset():
    df = load_data(DATA_PATH)
    df = clean_data(df)
    return df


@st.cache_data
def get_metrics_report():
    with open(os.path.join(MODELS_DIR, "metrics_report.json")) as f:
        return json.load(f)
    
# 🌊 Modern Flood Dashboard Theme

st.markdown("""
<style>


/* Main dashboard and sidebar background */
.stApp,
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #071526, #102f46) !important;
}

/* All headings and labels */
h1, h2, h3, label,
[data-testid="stMarkdownContainer"] p {
    color: #e8f8ff !important;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #e8f8ff;
}

/* Input fields */
.stSelectbox div[data-baseweb="select"],
.stTextInput input,
.stNumberInput input {
    background-color: #ffffff !important;
    color: #102f46 !important;
    border-radius: 10px !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(16, 55, 78, 0.8);
    border: 1px solid #20b9d2;
    border-radius: 15px;
    padding: 18px;
}

/* Make all dashboard text clearly visible */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stMarkdown,
[data-testid="stMarkdownContainer"] * {
    color: #ffffff !important;
}

/* Remove white line and default header */
header[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stHeader"] {
    border-bottom: none !important;
    box-shadow: none !important;
}

/* Make title bright */
h1, h2, h3 {
    color: #ffffff !important;
    text-shadow: 0 0 12px rgba(0, 210, 255, 0.25);
}



</style>
""", unsafe_allow_html=True)



# Guard: tell the user clearly if the model has not been trained yet
if not os.path.exists(f"{MODELS_DIR}/flood_model.pkl"):
    st.error(
        "No trained model found. Please run `python src/train_model.py` "
        "from the project folder first, then reload this dashboard."
    )
    st.stop()

model, scaler, encoders, feature_order = get_artifacts()
df = get_dataset()
metrics_report = get_metrics_report()

# ---------------------------------------------------------------------------
# Sidebar: input fields
# ---------------------------------------------------------------------------
st.sidebar.header("📍 Locality & Current Conditions")

states = sorted(df["State"].unique())
selected_state = st.sidebar.selectbox("State", states)

districts = sorted(df[df["State"] == selected_state]["District"].unique())
selected_district = st.sidebar.selectbox("District", districts)

localities = sorted(
    df[(df["State"] == selected_state) & (df["District"] == selected_district)][
        "Locality"
    ].unique()
)
selected_locality = st.sidebar.selectbox("Locality/Area", localities)

# Pre-fill river + coordinates based on the chosen locality, but still let
# the user override them (e.g. to test hypothetical scenarios)
locality_row = df[
    (df["State"] == selected_state)
    & (df["District"] == selected_district)
    & (df["Locality"] == selected_locality)
].iloc[0]

nearby_river = st.sidebar.text_input("Nearby River", value=str(locality_row["Nearby_River"]))
latitude = st.sidebar.number_input("Latitude", value=float(locality_row["Latitude"]), format="%.4f")
longitude = st.sidebar.number_input("Longitude", value=float(locality_row["Longitude"]), format="%.4f")

st.sidebar.markdown("---")
st.sidebar.subheader("Current Environmental Conditions")

rainfall = st.sidebar.slider("Rainfall (mm)", 0.0, 600.0, 150.0, step=5.0)
river_level = st.sidebar.slider("River Water Level (m)", 0.0, 15.0, 4.0, step=0.1)
distance_from_river = st.sidebar.slider("Distance from River (km)", 0.0, 30.0, 3.0, step=0.1)
elevation = st.sidebar.slider("Elevation (m)", 0.0, 1300.0, float(locality_row["Elevation_m"]), step=1.0)
temperature = st.sidebar.slider("Temperature (°C)", 5.0, 45.0, 27.0, step=0.5)
humidity = st.sidebar.slider("Humidity (%)", 10.0, 100.0, 75.0, step=1.0)
previous_flood = st.sidebar.selectbox(
    "Previous Flood Occurrence in this area?", ["No", "Yes"]
)
previous_flood_val = 1 if previous_flood == "Yes" else 0

predict_clicked = st.sidebar.button("🔮 Predict Flood Risk", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_predict, tab_data, tab_model, tab_safety, tab_terrain = st.tabs([
    "🔮 Prediction",
    "📊 Historical Data & Map",
    "🧠 Model Performance",
    "🛡️ Safety & Prevention",
    "🌍 Terrain & Flood Mapping"
])


# ---------------------------------------------------------------------------
# TAB 1: Prediction
# ---------------------------------------------------------------------------
with tab_predict:
    if predict_clicked:
        result = predict_flood(
            model, scaler, encoders, feature_order,
            state=selected_state, district=selected_district, locality=selected_locality,
            nearby_river=nearby_river, latitude=latitude, longitude=longitude,
            distance_from_river_km=distance_from_river, rainfall_mm=rainfall,
            river_water_level_m=river_level, temperature_c=temperature,
            humidity_percent=humidity, elevation_m=elevation,
            previous_flood_occurrence=previous_flood_val,
        )

        prob = result["flood_probability_percent"]
        risk = result["risk_level"]
        pred = result["prediction"]

        color = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}[risk]

        st.subheader(f"Location: {selected_state}, {selected_district} — {selected_locality}")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Rainfall", f"{rainfall} mm")
        col_b.metric("River Level", f"{river_level} m")
        col_c.metric("Distance from River", f"{distance_from_river} km")

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    title={"text": "Flood Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {"range": [0, 30], "color": "#d4f4dd"},
                            {"range": [30, 70], "color": "#fdebd0"},
                            {"range": [70, 100], "color": "#f9d6d5"},
                        ],
                    },
                )
            )
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Risk Level")
            st.markdown(
                f"<h1 style='color:{color}; text-align:center;'>{risk}</h1>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<p style='text-align:center;'>0–30% LOW · 30–70% MEDIUM · 70–100% HIGH</p>",
                unsafe_allow_html=True,
            )

        with col3:
            st.markdown("#### Prediction")
            emoji = "🚨" if pred == "FLOOD LIKELY" else "✅"
            st.markdown(
                f"<h2 style='text-align:center;'>{emoji} {pred}</h2>",
                unsafe_allow_html=True,
            )

        st.info(
            "⚠️ This result is a **statistical risk estimate** produced by a machine "
            "learning model trained on simulated historical data. It is **not** a "
            "verified or official flood warning. Always follow guidance from IMD, "
            "CWC and your local disaster management authority."
        )
    else:
        st.write("👈 Set the conditions in the sidebar and click **Predict Flood Risk**.")

# ---------------------------------------------------------------------------
# TAB 2: Historical data & map
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Historical Flood Statistics (simulated dataset)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", len(df))
    col2.metric("Flood Events", int(df["Flood_Occurred"].sum()))
    col3.metric("Flood Rate", f"{df['Flood_Occurred'].mean()*100:.1f}%")
    col4.metric("States Covered", df["State"].nunique())

    c1, c2 = st.columns(2)
    with c1:
        rainfall_fig = px.histogram(
            df, x="Rainfall_mm", color="Flood_Occurred",
            nbins=40, barmode="overlay",
            title="Rainfall Distribution: Flood vs No Flood",
            labels={"Flood_Occurred": "Flood Occurred"},
        )
        st.plotly_chart(rainfall_fig, use_container_width=True)

    with c2:
        state_fig = px.bar(
            df.groupby("State")["Flood_Occurred"].mean().sort_values(ascending=False).reset_index(),
            x="State", y="Flood_Occurred",
            title="Flood Rate by State",
            labels={"Flood_Occurred": "Flood Rate"},
        )
        state_fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(state_fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        scatter_fig = px.scatter(
            df, x="Distance_from_River_km", y="River_Water_Level_m",
            color="Flood_Occurred", title="River Level vs Distance from River",
            labels={"Flood_Occurred": "Flood Occurred"},
        )
        st.plotly_chart(scatter_fig, use_container_width=True)

    with c4:
        elev_fig = px.box(
            df, x="Flood_Occurred", y="Elevation_m",
            title="Elevation vs Flood Occurrence",
            labels={"Flood_Occurred": "Flood Occurred"},
        )
        st.plotly_chart(elev_fig, use_container_width=True)

    st.markdown("#### 🗺️ Flood Risk Map of India (by locality)")
    map_df = df.groupby(
        ["State", "District", "Locality", "Latitude", "Longitude"], as_index=False
    )["Flood_Occurred"].mean()
    map_df["Risk_Level"] = map_df["Flood_Occurred"].apply(
        lambda p: risk_level_from_probability(p * 100)
    )
    map_fig = px.scatter_map(
        map_df, lat="Latitude", lon="Longitude", color="Risk_Level",
        size=map_df["Flood_Occurred"].clip(lower=0.05),
        hover_name="Locality", hover_data=["State", "District"],
        color_discrete_map={"LOW": "green", "MEDIUM": "orange", "HIGH": "red"},
        zoom=3.5, height=500,
        center={"lat": 22.5, "lon": 80},
    )
    map_fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(map_fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: Model performance
# ---------------------------------------------------------------------------
with tab_model:
    st.subheader("Model Comparison")
    st.write(f"**Best model selected:** {metrics_report['best_model']}")

    comparison = metrics_report["comparison"]
    comp_df = pd.DataFrame(comparison).T[["accuracy", "precision", "recall", "f1_score"]]
    comp_df = comp_df.astype(float)
    st.dataframe(comp_df.style.highlight_max(axis=0, color="#d4f4dd"), use_container_width=True)

    comp_fig = px.bar(
        comp_df.reset_index().melt(id_vars="index"),
        x="index", y="value", color="variable", barmode="group",
        title="Model Comparison (Accuracy / Precision / Recall / F1)",
        labels={"index": "Model", "value": "Score", "variable": "Metric"},
    )
    st.plotly_chart(comp_fig, use_container_width=True)

    st.markdown("#### Confusion Matrix — Best Model")
    best_cm = comparison[metrics_report["best_model"]]["confusion_matrix"]
    cm_fig = px.imshow(
        best_cm, text_auto=True,
        x=["Predicted: No Flood", "Predicted: Flood"],
        y=["Actual: No Flood", "Actual: Flood"],
        color_continuous_scale="Blues",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.markdown("#### Feature Importance")
    importance = metrics_report.get("feature_importance", {})
    if importance:
        imp_df = pd.DataFrame(
            {"Feature": list(importance.keys()), "Importance": list(importance.values())}
        ).sort_values("Importance", ascending=True)
        imp_fig = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            title=f"What matters most to the {metrics_report['best_model']} model?",
        )
        st.plotly_chart(imp_fig, use_container_width=True)
    else:
        st.write("Feature importance is not available for this model type.")

    st.caption(
        "Note: These scores come from a model trained on a **simulated** dataset. "
        "Real-world accuracy will depend on the quality of real historical flood data used."
    )

# ------------------------------------------------
# TAB 4: FLOOD SAFETY AND PREVENTION
# ------------------------------------------------

with tab_safety:

    st.header("🛡️ Flood Safety & Prevention Guide")

    st.info(
        "Learn how to stay safe before, during and after a flood."
    )

    before, during, after = st.tabs(
        ["Before Flood", "During Flood", "After Flood"]
    )

    with before:
        st.subheader("Prepare Before a Flood")

        st.markdown("""
        - Check official weather and flood alerts.
        - Prepare an emergency kit with food, water and medicines.
        - Keep important documents in waterproof bags.
        - Identify nearby shelters and safe evacuation routes.
        - Keep drains clean and raise electrical appliances.
        - Make a family emergency plan.
        """)

    with during:
        st.subheader("Stay Safe During a Flood")

        st.warning("Follow official evacuation instructions.")

        st.markdown("""
        - Move to higher ground or an official shelter.
        - Never walk or drive through floodwater.
        - Stay away from electric poles and fallen wires.
        - Switch off electricity and gas if safe to do so.
        - Keep children and pets away from floodwater.
        - Do not believe or spread rumours.
        """)

    with after:
        st.subheader("Safety After a Flood")

        st.markdown("""
        - Return home only when authorities declare it safe.
        - Drink boiled or officially treated water.
        - Throw away food contaminated by floodwater.
        - Avoid damaged electrical equipment.
        - Clean and disinfect affected areas.
        - Seek medical help if you feel unwell.
        """)

    st.divider()

    st.subheader("🌱 Long-Term Flood Prevention")

    st.markdown("""
    - Promote rainwater harvesting.
    - Maintain proper drainage systems.
    - Protect wetlands and plant more trees.
    - Avoid construction in flood-prone areas.
    - Maintain embankments and flood barriers.
    - Organise community awareness programmes.
    """)

    st.caption(
        "Disclaimer: This guide provides general safety information. "
        "Always follow official government instructions and emergency alerts."
    )


# ==========================================
# TAB 5: TERRAIN & FLOOD MAPPING
# ==========================================

with tab_terrain:

    st.title("🌍 Terrain & Flood Mapping")
    st.write(
        "Analyze elevation, slope, HAND values "
        "and potential flood-affected areas."
    )

    st.info(
        "Upload a terrain CSV file containing geographic "
        "and elevation information for analysis."
    )

    uploaded_file = st.file_uploader(
        "Upload Terrain CSV Dataset",
        type=["csv"],
        key="terrain_csv"
    )

    if uploaded_file is not None:

        terrain_df = pd.read_csv(uploaded_file)

        st.subheader("📋 Dataset Preview")
        st.dataframe(terrain_df.head())

        required_columns = [
            "Latitude",
            "Longitude",
            "Elevation_m",
            "Slope_degree",
            "HAND_m"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in terrain_df.columns
        ]

        if missing_columns:

            st.error(
                "Missing columns: " + ", ".join(missing_columns)
            )

        else:

            terrain_df = terrain_df.dropna(
                subset=required_columns
            )

            if terrain_df.empty:
                st.warning("No valid terrain records found.")

            else:

                # 1. ELEVATION ANALYSIS
                st.header("1. Elevation Analysis")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Average Elevation",
                    f"{terrain_df['Elevation_m'].mean():.2f} m"
                )

                col2.metric(
                    "Minimum Elevation",
                    f"{terrain_df['Elevation_m'].min():.2f} m"
                )

                col3.metric(
                    "Maximum Elevation",
                    f"{terrain_df['Elevation_m'].max():.2f} m"
                )

                st.bar_chart(
                    terrain_df["Elevation_m"]
                )

                # 2. SLOPE ANALYSIS
                st.header("2. Slope Analysis")

                st.write(
                    "Slope represents how steep or flat the land is."
                )

                st.line_chart(
                    terrain_df["Slope_degree"]
                )

                # 3. HAND ANALYSIS
                st.header("3. HAND Analysis")

                st.write(
                    "HAND means Height Above Nearest Drainage. "
                    "Lower HAND values can indicate greater "
                    "flood susceptibility."
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Average HAND",
                    f"{terrain_df['HAND_m'].mean():.2f} m"
                )

                col2.metric(
                    "Minimum HAND",
                    f"{terrain_df['HAND_m'].min():.2f} m"
                )

                # 4. POTENTIAL FLOOD INUNDATION
                st.header("4. Potential Flood Inundation")

                threshold = st.slider(
                    "Select HAND threshold (metres)",
                    min_value=0.0,
                    max_value=float(
                        max(1, terrain_df["HAND_m"].max())
                    ),
                    value=min(
                        5.0,
                        float(max(1, terrain_df["HAND_m"].max()))
                    ),
                    step=0.5
                )

                terrain_df["Potential_Flood_Area"] = (
                    terrain_df["HAND_m"] <= threshold
                )

                affected = terrain_df[
                    terrain_df["Potential_Flood_Area"]
                ]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Potentially Susceptible Locations",
                    len(affected)
                )

                col2.metric(
                    "Total Locations",
                    len(terrain_df)
                )

                st.subheader("Potential Flood Area Map")

                st.map(
                    affected.rename(
                        columns={
                            "Latitude": "lat",
                            "Longitude": "lon"
                        }
                    )
                )

                st.subheader("Analysis Results")

                st.dataframe(
                    terrain_df[
                        [
                            "Latitude",
                            "Longitude",
                            "Elevation_m",
                            "Slope_degree",
                            "HAND_m",
                            "Potential_Flood_Area"
                        ]
                    ]
                )

                st.download_button(
                    "Download Analysis CSV",
                    terrain_df.to_csv(index=False),
                    file_name="terrain_analysis.csv",
                    mime="text/csv"
                )

                st.warning(
                    "This is a terrain-based susceptibility "
                    "demonstration, not an official flood forecast. "
                    "Results depend on the accuracy of the uploaded "
                    "terrain and drainage data."
                )

   