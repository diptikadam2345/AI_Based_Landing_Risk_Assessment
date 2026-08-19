"""
AI-Based Landing Risk Assessment
Streamlit application entry point.
"""

import os
import numpy as np
import streamlit as st
from PIL import Image

from config import FEATURE_RANGES
from utils.ml_model import load_model, predict_risk
from utils.risk_calculator import (
    calculate_risk_score,
    risk_level_from_score,
    safety_recommendation,
    major_risk_factors,
    factor_severity_breakdown,
    generate_landing_grid,
    top_safe_zones,
)
from utils.terrain_analysis import analyze_terrain_image
from utils.visualization import (
    risk_gauge,
    risk_factor_bar_chart,
    landing_zone_heatmap,
    hazard_distribution_chart,
    safe_vs_unsafe_chart,
)

st.set_page_config(
    page_title="AI-Based Landing Risk Assessment",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# THEME / CSS
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 20% 20%, #0d1428 0%, #05070f 55%, #05070f 100%);
    color: #e6f1ff;
}
[data-testid="stSidebar"] {
    background: #0a0f1e;
    border-right: 1px solid #1c2a4a;
}
h1, h2, h3, h4 {
    color: #e6f1ff !important;
    font-family: 'Segoe UI', Roboto, sans-serif;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4fd1ff, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.hero-subtitle {
    color: #9fb3d9;
    font-size: 1.1rem;
    margin-top: 0.2rem;
}
.glow-card {
    background: linear-gradient(145deg, #111a2e, #0c1424);
    border: 1px solid #22304d;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 0 18px rgba(79, 209, 255, 0.08);
    margin-bottom: 0.8rem;
}
.metric-label {
    color: #9fb3d9;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #e6f1ff;
}
.badge-low { color: #3ddc84; font-weight: 700; }
.badge-medium { color: #ffc93d; font-weight: 700; }
.badge-high { color: #ff4d5e; font-weight: 700; }
.stButton>button {
    background: linear-gradient(90deg, #4fd1ff, #7c6dfa);
    color: #05070f;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1.4rem;
}
.stButton>button:hover {
    filter: brightness(1.1);
    color: #05070f;
}
hr {
    border-color: #22304d;
}
.stars-bg {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        radial-gradient(1px 1px at 10% 20%, #fff, transparent),
        radial-gradient(1px 1px at 80% 10%, #fff, transparent),
        radial-gradient(1px 1px at 40% 70%, #fff, transparent),
        radial-gradient(1px 1px at 60% 40%, #fff, transparent),
        radial-gradient(1px 1px at 90% 80%, #fff, transparent),
        radial-gradient(1px 1px at 25% 55%, #fff, transparent);
    opacity: 0.5;
    z-index: -1;
    pointer-events: none;
}
</style>
<div class="stars-bg"></div>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def badge_class(level: str) -> str:
    return {"Low Risk": "badge-low", "Medium Risk": "badge-medium", "High Risk": "badge-high"}.get(
        level, ""
    )


# ----------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "page" not in st.session_state:
    st.session_state.page = "Home"

# ----------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------
st.sidebar.markdown("## 🪐 Mission Control")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Terrain Analysis", "Landing Risk Prediction", "Landing Zone Recommendation",
     "Visualization Dashboard", "About"],
    index=["Home", "Terrain Analysis", "Landing Risk Prediction", "Landing Zone Recommendation",
           "Visualization Dashboard", "About"].index(st.session_state.page),
)
st.session_state.page = page

st.sidebar.markdown("---")
st.sidebar.markdown("### Terrain Parameters")

inputs = {}
inputs["slope"] = st.sidebar.slider("Slope (degrees)", *FEATURE_RANGES["slope"], 15)
inputs["elevation"] = st.sidebar.slider("Elevation (meters)", *FEATURE_RANGES["elevation"], 500)
inputs["roughness"] = st.sidebar.slider("Terrain Roughness", *FEATURE_RANGES["roughness"], 30)
inputs["rock_density"] = st.sidebar.slider("Rock Density", *FEATURE_RANGES["rock_density"], 25)
inputs["crater_density"] = st.sidebar.slider("Crater Density", *FEATURE_RANGES["crater_density"], 20)
inputs["obstacle_density"] = st.sidebar.slider("Obstacle Density", *FEATURE_RANGES["obstacle_density"], 20)
inputs["soil_stability"] = st.sidebar.slider("Soil Stability", *FEATURE_RANGES["soil_stability"], 70)

st.sidebar.markdown("### Environmental Parameters")
inputs["temperature"] = st.sidebar.slider("Temperature (°C)", *FEATURE_RANGES["temperature"], -40)
inputs["radiation"] = st.sidebar.slider("Radiation Level", *FEATURE_RANGES["radiation"], 30)
inputs["distance_to_hazard"] = st.sidebar.slider("Distance to Hazard (m)", *FEATURE_RANGES["distance_to_hazard"], 200)
inputs["terrain_flatness"] = st.sidebar.slider("Terrain Flatness", *FEATURE_RANGES["terrain_flatness"], 60)

analyze_clicked = st.sidebar.button("🚀 Analyze Terrain", use_container_width=True)

if analyze_clicked:
    st.session_state.analyzed = True
    st.session_state.inputs = inputs

# Fallback: if user hasn't clicked yet, still use current slider values for display
active_inputs = st.session_state.get("inputs", inputs) if st.session_state.analyzed else inputs


# ----------------------------------------------------------------------
# SHARED COMPUTATION
# ----------------------------------------------------------------------
def compute_all(inputs_dict):
    model_bundle = load_model()
    ml_prediction, ml_probs = predict_risk(model_bundle, inputs_dict)

    score = calculate_risk_score(inputs_dict)
    level = risk_level_from_score(score)
    recommendation = safety_recommendation(level)
    top_factors = major_risk_factors(inputs_dict)
    breakdown = factor_severity_breakdown(inputs_dict)

    confidence = None
    if ml_probs:
        confidence = round(max(ml_probs.values()) * 100, 1)

    grid_scores, cell_records = generate_landing_grid(inputs_dict)
    safest = top_safe_zones(cell_records, top_n=3)

    return {
        "model_available": model_bundle is not None,
        "ml_prediction": ml_prediction,
        "ml_probs": ml_probs,
        "score": score,
        "level": level,
        "recommendation": recommendation,
        "top_factors": top_factors,
        "breakdown": breakdown,
        "confidence": confidence,
        "grid_scores": grid_scores,
        "cell_records": cell_records,
        "safest_zones": safest,
    }


results = compute_all(active_inputs)

# ----------------------------------------------------------------------
# PAGE: HOME
# ----------------------------------------------------------------------
if page == "Home":
    st.markdown('<div class="hero-title">AI-Based Landing Risk Assessment</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">AI-powered planetary terrain analysis and safe landing zone recommendation</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div class="glow-card">
        Develop an AI-powered landing assistance system that evaluates planetary terrain
        and recommends the safest landing locations by analyzing environmental hazards.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Objectives")
        st.markdown(
            """
            - Detect rocks, craters, and terrain hazards.
            - Calculate landing risk scores.
            - Recommend optimal landing zones.
            - Improve landing decision support.
            """
        )
    with col2:
        st.markdown("### Expected Outcomes")
        st.markdown(
            """
            - Increased landing success rates.
            - Reduced mission failure risks.
            - Improved autonomous landing capability.
            - Enhanced planetary exploration safety.
            """
        )

    st.write("")
    if st.button("🛰️ Start Terrain Analysis"):
        st.session_state.page = "Terrain Analysis"
        st.rerun()

    st.info(
        "This is an academic simulation/prototype. It is not certified or suitable "
        "for real spacecraft operation."
    )

    if not results["model_available"]:
        st.warning(
            "⚠️ No trained model found. Run `python generate_dataset.py` and "
            "`python train_model.py` to enable ML predictions."
        )

# ----------------------------------------------------------------------
# PAGE: TERRAIN ANALYSIS (Computer Vision)
# ----------------------------------------------------------------------
elif page == "Terrain Analysis":
    st.markdown("## 🔭 Terrain Analysis")
    st.caption("Upload a terrain image for a prototype computer-vision hazard scan.")

    uploaded_file = st.file_uploader("Upload terrain image", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
            image_np = np.array(pil_image)[:, :, ::-1].copy()  # RGB -> BGR

            with st.spinner("Running OpenCV hazard scan..."):
                cv_result = analyze_terrain_image(image_np)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original Image**")
                st.image(pil_image, use_container_width=True)
            with col2:
                st.markdown("**Detected Hazards**")
                annotated_rgb = cv_result["annotated_image"][:, :, ::-1]
                st.image(annotated_rgb, use_container_width=True)

            if not cv_result["success"]:
                st.warning("Could not fully analyze this image. Showing default/fallback values.")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(f'<div class="glow-card"><div class="metric-label">Rocks</div>'
                        f'<div class="metric-value">{cv_result["rock_count"]}</div></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="glow-card"><div class="metric-label">Craters</div>'
                        f'<div class="metric-value">{cv_result["crater_count"]}</div></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="glow-card"><div class="metric-label">Obstacles</div>'
                        f'<div class="metric-value">{cv_result["obstacle_count"]}</div></div>', unsafe_allow_html=True)
            m4.markdown(f'<div class="glow-card"><div class="metric-label">Roughness</div>'
                        f'<div class="metric-value">{cv_result["roughness_estimate"]}</div></div>', unsafe_allow_html=True)
            m5.markdown(f'<div class="glow-card"><div class="metric-label">Hazard Density</div>'
                        f'<div class="metric-value">{cv_result["hazard_density"]}</div></div>', unsafe_allow_html=True)

            st.caption("Prototype computer-vision estimate — not a research-grade NASA vision system.")

        except Exception:
            st.error("This image could not be processed. Please try a different image.")
    else:
        st.info("Upload a terrain image (JPG/PNG) to run the hazard scan.")

# ----------------------------------------------------------------------
# PAGE: LANDING RISK PREDICTION
# ----------------------------------------------------------------------
elif page == "Landing Risk Prediction":
    st.markdown("## 🎯 Landing Risk Prediction")

    if not st.session_state.analyzed:
        st.info("Set your terrain parameters in the sidebar and click **Analyze Terrain**.")

    score = results["score"]
    level = results["level"]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f'<div class="glow-card"><div class="metric-label">Risk Score</div>'
        f'<div class="metric-value">{score}/100</div></div>', unsafe_allow_html=True)
    c2.markdown(
        f'<div class="glow-card"><div class="metric-label">Risk Level</div>'
        f'<div class="metric-value {badge_class(level)}">{level}</div></div>', unsafe_allow_html=True)
    conf_display = f'{results["confidence"]}%' if results["confidence"] is not None else "N/A"
    c3.markdown(
        f'<div class="glow-card"><div class="metric-label">Model Confidence</div>'
        f'<div class="metric-value">{conf_display}</div></div>', unsafe_allow_html=True)
    ml_pred_display = results["ml_prediction"] if results["ml_prediction"] else "Model not trained"
    c4.markdown(
        f'<div class="glow-card"><div class="metric-label">ML Prediction</div>'
        f'<div class="metric-value">{ml_pred_display}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown(f"### {results['recommendation']}")

    st.markdown("#### Major Risk Factors")
    st.write(", ".join(f.replace("_", " ").title() for f in results["top_factors"]))

    if not results["model_available"]:
        st.warning(
            "No trained ML model found — showing rule-based risk score only. "
            "Run `python generate_dataset.py` then `python train_model.py`."
        )

    st.plotly_chart(risk_gauge(score), use_container_width=True)

# ----------------------------------------------------------------------
# PAGE: LANDING ZONE RECOMMENDATION
# ----------------------------------------------------------------------
elif page == "Landing Zone Recommendation":
    st.markdown("## 🛬 Landing Zone Recommendation")
    st.caption("Simulated 10×10 terrain grid based on current sidebar parameters.")

    safest = results["safest_zones"]
    safe_coords = [(r, c) for (r, c, label, s) in results["cell_records"][:3]]

    cols = st.columns(3)
    for i, (label, score) in enumerate(safest):
        cols[i].markdown(
            f'<div class="glow-card"><div class="metric-label">Zone {label}</div>'
            f'<div class="metric-value badge-low">Risk {score}</div></div>',
            unsafe_allow_html=True,
        )

    st.success(f"✅ Safest Zone: **{safest[0][0]}** (Risk {safest[0][1]})")

    st.plotly_chart(
        landing_zone_heatmap(results["grid_scores"], safe_coords),
        use_container_width=True,
    )

# ----------------------------------------------------------------------
# PAGE: VISUALIZATION DASHBOARD
# ----------------------------------------------------------------------
elif page == "Visualization Dashboard":
    st.markdown("## 📊 Visualization Dashboard")

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.plotly_chart(risk_gauge(results["score"]), use_container_width=True)
    with row1_c2:
        st.plotly_chart(risk_factor_bar_chart(results["breakdown"]), use_container_width=True)

    st.plotly_chart(landing_zone_heatmap(
        results["grid_scores"],
        [(r, c) for (r, c, label, s) in results["cell_records"][:3]]
    ), use_container_width=True)

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        approx_rocks = int(results["breakdown"].get("rock_density", 0) / 4)
        approx_craters = int(results["breakdown"].get("crater_density", 0) / 5)
        approx_obstacles = int(results["breakdown"].get("obstacle_density", 0) / 4)
        st.plotly_chart(
            hazard_distribution_chart(approx_rocks, approx_craters, approx_obstacles),
            use_container_width=True,
        )
    with row2_c2:
        st.plotly_chart(safe_vs_unsafe_chart(results["cell_records"]), use_container_width=True)

# ----------------------------------------------------------------------
# PAGE: ABOUT
# ----------------------------------------------------------------------
elif page == "About":
    st.markdown("## ℹ️ About This Project")
    st.markdown(
        """
        <div class="glow-card">
        <b>AI-Based Landing Risk Assessment</b> is an academic ML + Computer Vision
        prototype that simulates how an autonomous system might evaluate planetary
        terrain and recommend safer landing locations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### How the System Works")
    st.markdown(
        """
        1. **User Input** — terrain and environmental parameters
        2. **Terrain Analysis** — optional CV-based image hazard scan
        3. **Feature Extraction** — normalized terrain features
        4. **ML Model** — RandomForestClassifier prediction
        5. **Risk Score** — weighted 0–100 combined score
        6. **Landing Zone Analysis** — simulated 10×10 grid scoring
        7. **Safe Zone Recommendation** — top 3 lowest-risk zones
        8. **Visualization** — interactive dashboard charts
        """
    )

    st.markdown("### Why Random Forest?")
    st.markdown(
        """
        Random Forest was chosen because it handles non-linear relationships between
        terrain features well, is robust to noisy/synthetic data, resists overfitting
        through ensemble averaging, and provides a simple, explainable classification
        pipeline suitable for an academic demonstration.
        """
    )

