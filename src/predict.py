"""
predict.py
----------
Loads the saved model (flood_model.pkl), scaler and encoders, and provides
a simple function `predict_flood(...)` that takes the current conditions of
a locality and returns:
  - flood probability (%)
  - risk level (LOW / MEDIUM / HIGH)
  - final prediction (FLOOD LIKELY / FLOOD NOT LIKELY)

This file can also be run directly for a quick command-line demo:
    python src/predict.py
"""

import joblib
import pandas as pd

try:
    from src.data_preprocessing import ALL_FEATURES
except ImportError:
    from data_preprocessing import ALL_FEATURES

MODELS_DIR = "models"


def load_artifacts():
    """Load the trained model, scaler and encoders saved by train_model.py."""
    model = joblib.load(f"{MODELS_DIR}/flood_model.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    encoders = joblib.load(f"{MODELS_DIR}/encoders.pkl")
    feature_order = joblib.load(f"{MODELS_DIR}/feature_order.pkl")
    return model, scaler, encoders, feature_order


def risk_level_from_probability(probability_percent: float) -> str:
    """Convert a 0-100 probability into a LOW / MEDIUM / HIGH risk label."""
    if probability_percent < 30:
        return "LOW"
    elif probability_percent < 70:
        return "MEDIUM"
    else:
        return "HIGH"


def predict_flood(
    model, scaler, encoders, feature_order,
    state, district, locality, nearby_river,
    latitude, longitude, distance_from_river_km,
    rainfall_mm, river_water_level_m, temperature_c,
    humidity_percent, elevation_m, previous_flood_occurrence,
):
    """
    Take a single set of current conditions and return the flood prediction.
    Every argument corresponds to one feature the model was trained on.
    """
    input_dict = {
        "State": state,
        "District": district,
        "Locality": locality,
        "Nearby_River": nearby_river,
        "Latitude": latitude,
        "Longitude": longitude,
        "Distance_from_River_km": distance_from_river_km,
        "Rainfall_mm": rainfall_mm,
        "River_Water_Level_m": river_water_level_m,
        "Temperature_C": temperature_c,
        "Humidity_percent": humidity_percent,
        "Elevation_m": elevation_m,
        "Previous_Flood_Occurrence": previous_flood_occurrence,
    }
    input_df = pd.DataFrame([input_dict])

    # Encode categorical columns using the SAME encoders used in training
    for col in ["State", "District", "Locality", "Nearby_River"]:
        le = encoders[col]
        known_classes = set(le.classes_)
        value = str(input_df.at[0, col])
        if value not in known_classes:
            # Unseen location -> fall back to the first known class instead
            # of crashing. The dashboard also warns the user about this.
            value = le.classes_[0]
        input_df[col] = le.transform([value])

    # Keep the exact same feature order used during training
    input_df = input_df[feature_order]

    input_scaled = scaler.transform(input_df)

    probability_flood = model.predict_proba(input_scaled)[0][1]  # P(class = 1)
    probability_percent = round(probability_flood * 100, 2)
    risk_level = risk_level_from_probability(probability_percent)
    prediction_label = "FLOOD LIKELY" if probability_flood >= 0.5 else "FLOOD NOT LIKELY"

    return {
        "flood_probability_percent": probability_percent,
        "risk_level": risk_level,
        "prediction": prediction_label,
    }


if __name__ == "__main__":
    # Small demo using the example from the project brief
    model, scaler, encoders, feature_order = load_artifacts()

    result = predict_flood(
        model, scaler, encoders, feature_order,
        state="Assam", district="Dibrugarh", locality="Dibrugarh Town",
        nearby_river="Brahmaputra", latitude=27.48, longitude=94.90,
        distance_from_river_km=1.5, rainfall_mm=320, river_water_level_m=7.2,
        temperature_c=29, humidity_percent=88, elevation_m=85,
        previous_flood_occurrence=1,
    )

    print("Location: Assam, Dibrugarh")
    print("Rainfall: 320 mm")
    print("River Level: 7.2 m")
    print("Distance from River: 1.5 km")
    print("Elevation: 85 m")
    print()
    print(f"Flood Probability: {result['flood_probability_percent']}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Prediction: {result['prediction']}")
    print()
    print("Note: This is a risk prediction based on a simulated dataset, not a guaranteed flood warning.")
