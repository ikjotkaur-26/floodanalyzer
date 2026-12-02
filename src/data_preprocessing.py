"""
data_preprocessing.py
----------------------
All the data-loading, cleaning and encoding logic lives here so that
`train_model.py`, `predict.py` and `app.py` can all reuse the exact same
steps (this avoids the classic bug where the app encodes data differently
from how the model was trained).

Beginner note: think of this file as a small "toolbox" of functions. Every
other file just imports and calls these functions instead of repeating code.
"""

import pandas as pd
import numpy as np

# The columns that are numeric and used directly as model inputs
NUMERIC_FEATURES = [
    "Latitude",
    "Longitude",
    "Distance_from_River_km",
    "Rainfall_mm",
    "River_Water_Level_m",
    "Temperature_C",
    "Humidity_percent",
    "Elevation_m",
    "Previous_Flood_Occurrence",
]

# The text/categorical columns that need to be encoded into numbers
CATEGORICAL_FEATURES = ["State", "District", "Locality", "Nearby_River"]

TARGET_COLUMN = "Flood_Occurred"

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV file into a pandas DataFrame."""
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic data cleaning:
    1. Drop exact duplicate rows.
    2. Fill missing numeric values with the column median
       (median is used instead of mean because it is less affected by
       extreme outliers such as an unusually high rainfall reading).
    3. Fill any missing categorical values with the word 'Unknown'.
    """
    df = df.drop_duplicates().copy()

    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].isna().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna("Unknown")

    return df


def encode_categorical_features(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """
    Convert text categorical columns (State, District, Locality, Nearby_River)
    into numbers using Label Encoding, since Scikit-learn models only accept
    numeric input.

    Parameters
    ----------
    df       : DataFrame that already contains the categorical columns.
    encoders : dict of {column_name: fitted LabelEncoder}. Pass the encoders
               that were fitted during training when you want to transform
               NEW data (e.g. in predict.py / app.py) so the same
               category -> number mapping is used everywhere.
    fit      : If True, a NEW encoder is fitted for each column (used only
               during training). If False, the provided encoders are reused
               to transform new/unseen data.

    Returns
    -------
    df       : DataFrame with categorical columns replaced by their encoded
               numeric versions.
    encoders : the dict of encoders (so it can be saved with joblib).
    """
    from sklearn.preprocessing import LabelEncoder

    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_FEATURES:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Any category not seen during training is mapped to a new
            # "unseen" bucket instead of crashing the app.
            known_classes = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known_classes else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    return df, encoders


def get_feature_matrix_and_target(df: pd.DataFrame):
    """Split a cleaned & encoded DataFrame into features (X) and target (y)."""
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]
    return X, y


def prepare_training_data(csv_path: str):
    """
    Convenience function used by train_model.py:
    load -> clean -> encode -> split into X, y.
    Returns X, y and the fitted encoders.
    """
    df = load_data(csv_path)
    df = clean_data(df)
    df, encoders = encode_categorical_features(df, encoders=None, fit=True)
    X, y = get_feature_matrix_and_target(df)
    return X, y, encoders, df
