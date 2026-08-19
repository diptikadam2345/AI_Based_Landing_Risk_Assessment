"""
Computes a 0-100 landing risk score and related interpretation from
terrain/environmental inputs.
"""

import numpy as np

from config import FEATURE_RANGES, LOW_RISK_MAX, MEDIUM_RISK_MAX

# Weights for factors that increase risk (positive) or decrease risk (negative)
WEIGHTS = {
    "slope": 0.18,
    "roughness": 0.13,
    "rock_density": 0.13,
    "crater_density": 0.13,
    "obstacle_density": 0.10,
    "radiation": 0.08,
    "temperature": 0.03,
    "soil_stability": -0.10,
    "distance_to_hazard": -0.08,
    "terrain_flatness": -0.10,
    "elevation": 0.02,
}


def _normalize(name, value):
    low, high = FEATURE_RANGES[name]
    value = max(low, min(high, value))
    return (value - low) / (high - low)


def calculate_risk_score(inputs: dict) -> float:
    """Combine weighted, normalized features into a 0-100 risk score."""
    score = 0.0
    total_weight = 0.0
    for name, weight in WEIGHTS.items():
        if name not in inputs:
            continue
        normalized = _normalize(name, inputs[name])
        contribution = normalized if weight > 0 else (1 - normalized)
        score += abs(weight) * contribution
        total_weight += abs(weight)

    if total_weight == 0:
        return 0.0

    raw_score = (score / total_weight) * 100
    return round(max(0.0, min(100.0, raw_score)), 1)


def risk_level_from_score(score: float) -> str:
    if score <= LOW_RISK_MAX:
        return "Low Risk"
    elif score <= MEDIUM_RISK_MAX:
        return "Medium Risk"
    return "High Risk"


def safety_recommendation(level: str) -> str:
    mapping = {
        "Low Risk": "Recommended for landing.",
        "Medium Risk": "Landing possible with caution.",
        "High Risk": "Landing not recommended.",
    }
    return mapping.get(level, "Insufficient data.")


def major_risk_factors(inputs: dict, top_n: int = 3):
    """Return the top contributing risk factors, ranked by weighted contribution."""
    contributions = []
    for name, weight in WEIGHTS.items():
        if name not in inputs:
            continue
        normalized = _normalize(name, inputs[name])
        contribution = normalized if weight > 0 else (1 - normalized)
        contributions.append((name, abs(weight) * contribution))

    contributions.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in contributions[:top_n]]


def factor_severity_breakdown(inputs: dict) -> dict:
    """Return per-factor severity (0-100) for bar chart visualization."""
    breakdown = {}
    for name, weight in WEIGHTS.items():
        if name not in inputs:
            continue
        normalized = _normalize(name, inputs[name])
        contribution = normalized if weight > 0 else (1 - normalized)
        breakdown[name] = round(contribution * 100, 1)
    return breakdown


def generate_landing_grid(base_inputs: dict, grid_size: int = 10, seed_offset: int = 0):
    """
    Simulate a grid_size x grid_size terrain grid. Each cell's risk score is
    derived by jittering the base terrain inputs, so the grid responds to
    whatever values the user has set in the sidebar.

    Returns a 2D numpy array of risk scores and a list of
    (row, col, zone_label, risk_score) tuples sorted by ascending risk.
    """
    rng = np.random.default_rng(42 + seed_offset)
    grid_scores = np.zeros((grid_size, grid_size))
    cell_records = []

    for r in range(grid_size):
        for c in range(grid_size):
            jittered = {}
            for name, value in base_inputs.items():
                if name not in FEATURE_RANGES:
                    continue
                low, high = FEATURE_RANGES[name]
                span = (high - low) * 0.18
                jitter = rng.uniform(-span, span)
                jittered[name] = max(low, min(high, value + jitter))

            score = calculate_risk_score(jittered)
            grid_scores[r, c] = score

            col_letter = chr(ord("A") + c) if c < 26 else f"C{c}"
            zone_label = f"{col_letter}{r + 1}"
            cell_records.append((r, c, zone_label, score))

    cell_records.sort(key=lambda x: x[3])
    return grid_scores, cell_records


def top_safe_zones(cell_records, top_n: int = 3):
    """Return the top_n safest zones as (zone_label, risk_score) tuples."""
    return [(label, score) for (_, _, label, score) in cell_records[:top_n]]
