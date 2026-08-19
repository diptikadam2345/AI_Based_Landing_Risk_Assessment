# AI-Based Landing Risk Assessment

An AI-powered landing assistance system that evaluates planetary terrain and
recommends the safest landing locations by analyzing environmental hazards.

> **Note:** This is an academic/B.Tech project simulation and prototype. It is
> **not** suitable for real spacecraft or mission-critical operations.

## Objectives

- Detect rocks, craters, and terrain hazards.
- Calculate landing risk scores.
- Recommend optimal landing zones.
- Improve landing decision support.

## Expected Outcomes

- Increased landing success rates.
- Reduced mission failure risks.
- Improved autonomous landing capability.
- Enhanced planetary exploration safety.

## Features

- Interactive dark-themed "mission control" Streamlit dashboard
- ML-based landing risk classification (Low / Medium / High) via RandomForest
- Rule-based 0–100 risk scoring engine combining terrain + environmental factors
- Prototype OpenCV terrain image analysis (rocks, craters, edges, roughness)
- Simulated 10×10 landing zone grid with heatmap and top-3 safe zone recommendation
- Dynamic Plotly dashboard: gauge, risk factor bars, heatmap, hazard distribution,
  safe-vs-unsafe pie chart — all update after clicking **Analyze Terrain**
- Robust error handling — the app never crashes on missing model, missing
  dataset, or bad image uploads

## Technologies

Python 3.10+, Streamlit, Pandas, NumPy, Scikit-learn, OpenCV, Matplotlib,
Plotly, Joblib, Pillow. Fully local — no external APIs, no internet required
at runtime.

## Architecture

```
AI-Based-Landing-Risk-Assessment/
├── app.py                  # Streamlit application (all pages)
├── train_model.py          # Trains + saves the RandomForest model
├── generate_dataset.py     # Generates synthetic terrain dataset
├── config.py                # Shared constants/paths
├── data/terrain_data.csv    # Synthetic training data
├── models/landing_risk_model.pkl
└── utils/
    ├── ml_model.py          # Model loading + prediction
    ├── terrain_analysis.py  # OpenCV image hazard scan
    ├── risk_calculator.py   # Risk score + landing zone grid logic
    └── visualization.py     # Plotly chart builders
```

## ML Workflow

1. `generate_dataset.py` creates ≥1000 synthetic terrain records with
   realistic feature relationships (higher slope/roughness/rock & crater
   density/radiation → higher risk; higher soil stability/distance-to-hazard
   → lower risk), plus noise so classes aren't perfectly separable.
2. `train_model.py` splits the data, trains a `RandomForestClassifier`,
   prints accuracy + classification report, and saves the model with `joblib`.
3. `app.py` loads the saved model and runs live predictions from sidebar
   inputs.

## Computer Vision Workflow

Uploaded terrain images are processed with OpenCV: grayscale conversion →
Gaussian blur → Otsu thresholding + contour detection (rocks) → Hough Circle
Transform (craters) → Canny edges (roughness proxy). Detected hazards are
drawn on the image and summarized as counts/densities. This is a labeled
prototype, not a research-grade vision system, and never crashes on
unsuitable images.

## How the System Works

```
User Input
  ↓
Terrain Analysis
  ↓
Feature Extraction
  ↓
ML Model
  ↓
Risk Score
  ↓
Landing Zone Analysis
  ↓
Safe Zone Recommendation
  ↓
Visualization
```

**Why Random Forest?** It handles non-linear relationships between terrain
features well, is robust to noisy/synthetic data, resists overfitting via
ensemble averaging, and stays simple and explainable — ideal for an academic
demo and viva.

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python generate_dataset.py
python train_model.py
streamlit run app.py
```

If the model or dataset is missing, the app still runs and shows a clear
in-app instruction to run the two commands above.

## Screenshots

_Add screenshots of the Home, Terrain Analysis, Risk Prediction, and
Dashboard pages here._

## Future Enhancements

- Real planetary imagery datasets (e.g. lunar/Mars orbital imagery)
- Deep-learning-based crater/rock segmentation (CNN/U-Net)
- 3D terrain elevation modeling
- Multi-sensor fusion (LIDAR, thermal, radar)
- Real-time video terrain scanning during descent simulation
