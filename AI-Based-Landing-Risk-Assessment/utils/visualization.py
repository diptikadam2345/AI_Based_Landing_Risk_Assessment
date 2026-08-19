"""
Builds Plotly figures for the dashboard, styled to match the dark
aerospace theme.
"""

import numpy as np
import plotly.graph_objects as go

DARK_BG = "#0b0f1f"
CARD_BG = "#111a2e"
ACCENT = "#4fd1ff"
LOW_COLOR = "#3ddc84"
MED_COLOR = "#ffc93d"
HIGH_COLOR = "#ff4d5e"
TEXT_COLOR = "#e6f1ff"


def _apply_dark_layout(fig, title=None, height=320):
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR, family="Segoe UI, Roboto, sans-serif"),
        title=title,
        height=height,
        margin=dict(l=30, r=30, t=50 if title else 20, b=30),
    )
    return fig


def risk_gauge(score: float):
    color = LOW_COLOR if score <= 30 else (MED_COLOR if score <= 60 else HIGH_COLOR)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"color": TEXT_COLOR}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": TEXT_COLOR},
                "bar": {"color": color},
                "bgcolor": CARD_BG,
                "steps": [
                    {"range": [0, 30], "color": "rgba(61,220,132,0.25)"},
                    {"range": [30, 60], "color": "rgba(255,201,61,0.25)"},
                    {"range": [60, 100], "color": "rgba(255,77,94,0.25)"},
                ],
                "threshold": {
                    "line": {"color": color, "width": 4},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )
    return _apply_dark_layout(fig, title="Landing Risk Gauge", height=300)


def risk_factor_bar_chart(breakdown: dict):
    labels = [k.replace("_", " ").title() for k in breakdown.keys()]
    values = list(breakdown.values())
    colors = [
        LOW_COLOR if v <= 30 else (MED_COLOR if v <= 60 else HIGH_COLOR) for v in values
    ]

    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
    fig.update_xaxes(range=[0, 100], gridcolor="#22304d")
    fig.update_yaxes(gridcolor="#22304d")
    return _apply_dark_layout(fig, title="Risk Factor Severity", height=380)


def landing_zone_heatmap(grid_scores: np.ndarray, safe_zone_coords=None):
    fig = go.Figure(
        go.Heatmap(
            z=grid_scores,
            colorscale=[
                [0.0, LOW_COLOR],
                [0.5, MED_COLOR],
                [1.0, HIGH_COLOR],
            ],
            zmin=0,
            zmax=100,
            colorbar=dict(title="Risk"),
        )
    )

    if safe_zone_coords:
        ys, xs = zip(*safe_zone_coords)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                marker=dict(size=16, color="white", symbol="star", line=dict(color="black", width=1)),
                name="Safest Zones",
            )
        )

    fig.update_yaxes(autorange="reversed")
    return _apply_dark_layout(fig, title="Landing Zone Risk Heatmap", height=420)


def hazard_distribution_chart(rock_count, crater_count, obstacle_count):
    labels = ["Rocks", "Craters", "Other Obstacles"]
    values = [rock_count, crater_count, max(0, obstacle_count - rock_count - crater_count)]
    fig = go.Figure(
        go.Bar(x=labels, y=values, marker_color=[ACCENT, HIGH_COLOR, MED_COLOR])
    )
    fig.update_yaxes(gridcolor="#22304d")
    return _apply_dark_layout(fig, title="Terrain Hazard Distribution", height=320)


def safe_vs_unsafe_chart(cell_records, low_max=30, medium_max=60):
    low = sum(1 for *_, s in cell_records if s <= low_max)
    medium = sum(1 for *_ , s in cell_records if low_max < s <= medium_max)
    high = sum(1 for *_ , s in cell_records if s > medium_max)

    fig = go.Figure(
        go.Pie(
            labels=["Low Risk", "Medium Risk", "High Risk"],
            values=[low, medium, high],
            marker=dict(colors=[LOW_COLOR, MED_COLOR, HIGH_COLOR]),
            hole=0.45,
        )
    )
    return _apply_dark_layout(fig, title="Safe vs Unsafe Zones", height=340)
