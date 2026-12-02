"""
train_model.py
---------------
This script:
1. Loads and preprocesses the flood dataset.
2. Splits it into training and testing sets.
3. Trains three models: Logistic Regression, Decision Tree, Random Forest.
4. Evaluates and compares them (accuracy, precision, recall, F1, confusion matrix).
5. Selects the best model (highest F1-score) and saves it + the encoders +
   the scaler + the metrics report to the `models/` folder using joblib.

Run this from the project's root folder:
    python src/train_model.py
"""

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Allow running this script directly (python src/train_model.py) as well as
# importing it as a module.
try:
    from src.data_preprocessing import prepare_training_data, ALL_FEATURES
except ImportError:
    from data_preprocessing import prepare_training_data, ALL_FEATURES

DATA_PATH = "data/flood_data.csv"
MODELS_DIR = "models"


def train_and_compare_models():
    print("Step 1/5: Loading and preprocessing data...")
    X, y, encoders, full_df = prepare_training_data(DATA_PATH)
    print(f"  -> {X.shape[0]} rows, {X.shape[1]} features after cleaning.")

    print("Step 2/5: Splitting into train/test sets (80/20 split)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling helps Logistic Regression converge properly and treats all
    # numeric features fairly. Tree-based models don't strictly need it,
    # but it does not hurt them, so we apply the same scaled data everywhere
    # for simplicity and to keep a single saved scaler for the whole app.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Step 3/5: Training models (Logistic Regression, Decision Tree, Random Forest)...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        results[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        trained_models[name] = model

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=["No Flood", "Flood"]))

    print("Step 4/5: Comparing models and selecting the best one (by F1-score)...")
    comparison_df = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1_score"]]
    print("\nModel comparison table:")
    print(comparison_df)

    best_model_name = comparison_df["f1_score"].astype(float).idxmax()
    best_model = trained_models[best_model_name]
    print(f"\nBest model selected: {best_model_name}")

    print("Step 5/5: Saving model, scaler, encoders and metrics to 'models/' ...")
    joblib.dump(best_model, f"{MODELS_DIR}/flood_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(encoders, f"{MODELS_DIR}/encoders.pkl")
    joblib.dump(ALL_FEATURES, f"{MODELS_DIR}/feature_order.pkl")

    # Also compute feature importance if the best model supports it
    # (Random Forest / Decision Tree do, Logistic Regression uses coefficients)
    if hasattr(best_model, "feature_importances_"):
        importance = dict(zip(ALL_FEATURES, best_model.feature_importances_.tolist()))
    elif hasattr(best_model, "coef_"):
        importance = dict(zip(ALL_FEATURES, np.abs(best_model.coef_[0]).tolist()))
    else:
        importance = {}

    metrics_report = {
        "best_model": best_model_name,
        "comparison": results,
        "feature_importance": importance,
        "test_set_size": len(y_test),
        "train_set_size": len(y_train),
    }

    with open(f"{MODELS_DIR}/metrics_report.json", "w") as f:
        json.dump(metrics_report, f, indent=2)

    print("\nAll done! Saved files:")
    print("  models/flood_model.pkl      - the trained model")
    print("  models/scaler.pkl           - the fitted StandardScaler")
    print("  models/encoders.pkl         - LabelEncoders for categorical columns")
    print("  models/feature_order.pkl    - exact feature order expected by the model")
    print("  models/metrics_report.json  - accuracy/precision/recall/F1 + confusion matrices")

    return metrics_report


if __name__ == "__main__":
    train_and_compare_models()
