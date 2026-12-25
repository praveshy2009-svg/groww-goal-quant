"""
app.py
GoalShield: Probability-based goal funding simulator built on monte_carlo.py and stress_tests.py.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from monte_carlo import GoalParams, ShockSpec, run_simulation
from stress_tests import compare_deadband_impact, run_stress_matrix

st.set_page_config(
    page_title="GoalShield | Probability-First Goal Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimalist Groww-inspired styling (clean typography, subtle borders, zero emojis)
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        h1, h2, h3 {
            letter-spacing: -0.02em;
            font-weight: 600;
        }
        .gs-subtitle {
            color: #8b949e;
            font-size: 0.98rem;
            margin-top: -0.6rem;
            margin-bottom: 1.4rem;
        }
        .gs-card {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 1rem 1.2rem;
            background: rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .gs-card-title {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #00d09c;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .gs-card-body {
            font-size: 0.95rem;
            line-height: 1.45;
        }
        .gs-divider {
            border-top: 1px solid rgba(148, 163, 184, 0.18);
            margin: 1.2rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


PRESETS = {
    "Bike (24m - Aarav Benchmark)": {
        "start_corpus": 40_000,
        "monthly_sip": 3_000,
        "horizon_months": 24,
        "current_price": 120_000,
        "annual_inflation": 5.0,
    },
    "Laptop & Gear (12m)": {
        "start_corpus": 20_000,
        "monthly_sip": 4_500,
        "horizon_months": 12,
        "current_price": 75_000,
        "annual_inflation": 6.0,
    },
    "Wedding / Family Event (36m)": {
        "start_corpus": 75_000,
        "monthly_sip": 8_000,
        "horizon_months": 36,
        "current_price": 350_000,
        "annual_inflation": 7.0,
    },
    "Custom Goal": {
        "start_corpus": 50_000,
        "monthly_sip": 5_000,
        "horizon_months": 24,
        "current_price": 180_000,
        "annual_inflation": 6.0,
    },
}


def build_glidepath(horizon_months: int, initial_eq: float, final_eq: float) -> np.ndarray:
    """Linear step-down equity glide path from initial_eq to final_eq."""
    if horizon_months <= 1:
        return np.array([final_eq], dtype=np.float64)
    return np.linspace(initial_eq, final_eq, horizon_months, dtype=np.float64)


def format_inr(value: float) -> str:
    return f"Rs. {value:,.0f}"


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)


# Sidebar Controls
with st.sidebar:
    st.markdown("### Goal Configuration")
    preset_name = st.selectbox("Goal preset", list(PRESETS.keys()), index=0)
    preset = PRESETS[preset_name]

    start_corpus = st.number_input(
        "Starting corpus (Rs.)",
        min_value=0,
        max_value=5_000_000,
        value=int(preset["start_corpus"]),
        step=5_000,
    )
    monthly_sip = st.number_input(
        "Monthly SIP (Rs.)",
        min_value=0,
        max_value=500_000,
        value=int(preset["monthly_sip"]),
        step=500,
    )
    horizon_months = st.slider(
        "Horizon (months)",
        min_value=6,
        max_value=60,
        value=int(preset["horizon_months"]),
        step=3,
    )
    current_price = st.number_input(
        "Current goal price (Rs.)",
        min_value=10_000,
        max_value=10_000_000,
        value=int(preset["current_price"]),
        step=5_000,
    )
