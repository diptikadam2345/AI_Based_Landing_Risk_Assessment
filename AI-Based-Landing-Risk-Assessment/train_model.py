"""
Trains a RandomForestClassifier on the synthetic terrain dataset and
saves the trained model with joblib.

Run:
    python train_model.py
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from config import (
    DATASET_PATH,
    MODEL_PATH,
    MODEL_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_SEED,
)


def main():
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found. Run 'python generate_dataset.py' first.")
        return

    df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Test Accuracy: {accuracy:.4f}\n")
    print("Classification Report:")
    print(report)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_columns": FEATURE_COLUMNS},
        MODEL_PATH,
    )
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
