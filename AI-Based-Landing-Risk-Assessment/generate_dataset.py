"""
Generates a synthetic planetary terrain dataset used to train the
landing risk classification model.

Run:
    python generate_dataset.py
"""

import os
import numpy as np
import pandas as pd

from config import DATASET_PATH, DATA_DIR, RANDOM_SEED, FEATURE_RANGES

N_SAMPLES = 1500


def generate_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    def uniform(name):
        low, high = FEATURE_RANGES[name]
        return rng.uniform(low, high, n_samples)

    slope = uniform("slope")
    elevation = uniform("elevation")
    roughness = uniform("roughness")
    rock_density = uniform("rock_density")
    crater_density = uniform("crater_density")
    obstacle_density = uniform("obstacle_density")
    temperature = uniform("temperature")
    radiation = uniform("radiation")
    soil_stability = uniform("soil_stability")
    distance_to_hazard = uniform("distance_to_hazard")
    terrain_flatness = uniform("terrain_flatness")

    # Normalize each feature to 0-1 to build a weighted hazard score.
    def norm(values, name):
        low, high = FEATURE_RANGES[name]
        return (values - low) / (high - low)

    hazard_score = (
        0.20 * norm(slope, "slope")
        + 0.15 * norm(roughness, "roughness")
        + 0.15 * norm(rock_density, "rock_density")
        + 0.15 * norm(crater_density, "crater_density")
        + 0.10 * norm(obstacle_density, "obstacle_density")
        + 0.10 * norm(radiation, "radiation")
        - 0.08 * norm(soil_stability, "soil_stability")
        - 0.07 * norm(distance_to_hazard, "distance_to_hazard")
        - 0.10 * norm(terrain_flatness, "terrain_flatness")
    )

    # Add noise so the classes are not perfectly separable.
    noise = rng.normal(0, 0.07, n_samples)
    hazard_score = hazard_score + noise

    # Rescale hazard_score to 0-100 for readability/debugging.
    hazard_score_scaled = np.clip(
        (hazard_score - hazard_score.min())
        / (hazard_score.max() - hazard_score.min())
        * 100,
        0,
        100,
    )

    # Use tercile cutoffs on the actual score distribution so classes stay
    # reasonably balanced regardless of the underlying weight formula.
    low_cut = np.percentile(hazard_score_scaled, 33)
    high_cut = np.percentile(hazard_score_scaled, 67)
    landing_risk = np.where(
        hazard_score_scaled <= low_cut,
        "Low Risk",
        np.where(hazard_score_scaled <= high_cut, "Medium Risk", "High Risk"),
    )

    df = pd.DataFrame(
        {
            "slope": slope,
            "elevation": elevation,
            "roughness": roughness,
            "rock_density": rock_density,
            "crater_density": crater_density,
            "obstacle_density": obstacle_density,
            "temperature": temperature,
            "radiation": radiation,
            "soil_stability": soil_stability,
            "distance_to_hazard": distance_to_hazard,
            "terrain_flatness": terrain_flatness,
            "landing_risk": landing_risk,
        }
    )

    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Generated {len(df)} synthetic terrain records.")
    print(f"Saved to: {DATASET_PATH}")
    print("\nClass distribution:")
    print(df["landing_risk"].value_counts())


if __name__ == "__main__":
    main()
