"""
Loads the trained model and runs predictions.
"""

import os
import joblib
import pandas as pd

from config import MODEL_PATH, FEATURE_COLUMNS


def load_model():
    """Load the trained model bundle. Returns None if unavailable."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle
    except Exception:
        return None


def predict_risk(model_bundle, feature_values: dict):
    """
    Run a prediction given a dict of feature values.
    Returns (predicted_class, class_probabilities) or (None, None) on failure.
    """
    if model_bundle is None:
        return None, None

    model = model_bundle["model"]
    columns = model_bundle.get("feature_columns", FEATURE_COLUMNS)

    row = pd.DataFrame([[feature_values.get(c, 0) for c in columns]], columns=columns)

    try:
        prediction = model.predict(row)[0]
        probabilities = model.predict_proba(row)[0]
        prob_dict = dict(zip(model.classes_, probabilities))
        return prediction, prob_dict
    except Exception:
        return None, None
