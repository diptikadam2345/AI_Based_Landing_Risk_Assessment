"""
Central configuration for the AI-Based Landing Risk Assessment project.
Keeping all constants here avoids duplication across modules.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATASET_PATH = os.path.join(DATA_DIR, "terrain_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "landing_risk_model.pkl")

RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "slope",
    "elevation",
    "roughness",
    "rock_density",
    "crater_density",
    "obstacle_density",
    "temperature",
    "radiation",
    "soil_stability",
    "distance_to_hazard",
    "terrain_flatness",
]

TARGET_COLUMN = "landing_risk"
RISK_CLASSES = ["Low Risk", "Medium Risk", "High Risk"]

# Risk score band boundaries (0-100 scale)
LOW_RISK_MAX = 30
MEDIUM_RISK_MAX = 60

# Default slider ranges used across the app and dataset generator
FEATURE_RANGES = {
    "slope": (0, 45),                # degrees
    "elevation": (-2000, 5000),      # meters
    "roughness": (0, 100),           # index
    "rock_density": (0, 100),        # % coverage
    "crater_density": (0, 100),      # % coverage
    "obstacle_density": (0, 100),    # % coverage
    "temperature": (-150, 50),       # Celsius
    "radiation": (0, 100),           # index
    "soil_stability": (0, 100),      # % stability (higher = safer)
    "distance_to_hazard": (0, 500),  # meters (higher = safer)
    "terrain_flatness": (0, 100),    # % flatness (higher = safer)
}
