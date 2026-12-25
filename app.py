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
    annual_inflation = st.slider(
        "Expected inflation (% / yr)",
        min_value=2.0,
        max_value=12.0,
        value=float(preset["annual_inflation"]),
        step=0.5,
    )

    st.markdown("---")
    st.markdown("### Engine Controls")
    initial_eq = st.slider("Starting equity weight (%)", 0, 80, 45, step=5) / 100.0
    final_eq = st.slider("Ending equity weight (%)", 0, 50, 0, step=5) / 100.0
    deadband_pct = st.slider("Rebalance deadband (+/- %)", 0, 10, 5, step=1) / 100.0
    profit_lock_enabled = st.checkbox("Enable optimal-stopping profit lock", value=True)
    use_fat_tails = st.checkbox("Student-t fat tails (df=5)", value=True)

    st.markdown("---")
    n_sims = st.select_slider("Monte Carlo paths", options=[2_000, 5_000, 10_000, 20_000], value=10_000)


params = GoalParams(
    start_corpus=float(start_corpus),
    monthly_sip=float(monthly_sip),
    horizon_months=int(horizon_months),
    current_price=float(current_price),
    annual_inflation=annual_inflation / 100.0,
    use_fat_tails=use_fat_tails,
    deadband_pct=deadband_pct,
    profit_lock_enabled=profit_lock_enabled,
)
weights = build_glidepath(params.horizon_months, initial_eq, final_eq)

base_res = run_simulation(params=params, target_weights=weights, n_sims=n_sims, seed=42)

# Header
st.title("GoalShield")
st.markdown(
    '<div class="gs-subtitle">'
    "Goal-as-a-liability simulation engine: funding probability, fat-tail CVaR, drift deadbands, and optimal-stopping profit locks."
    "</div>",
    unsafe_allow_html=True,
)

tab_overview, tab_stress, tab_method = st.tabs(
    ["Overview & Allocation", "Scenario Stress-Test", "Methodology"]
)

# TAB 1: Overview & Allocation
with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Inflation-Adjusted Target", format_inr(base_res.target_amount))
    k2.metric("Funding Probability", f"{base_res.funding_prob:.1f}%")
    k3.metric("Median Ending Wealth", format_inr(base_res.median_wealth))
    k4.metric("5% CVaR (Tail Floor)", format_inr(base_res.cvar_05))

    # Plain-language recommendation banner (deterministic rule output, zero LLM hallucination)
    if base_res.funding_prob >= 85.0:
        rec_title = "GoalShield Recommendation: Hold & Protect"
        rec_text = (
            f"Current glide path maintains a {base_res.funding_prob:.1f}% probability of reaching "
            f"{format_inr(base_res.target_amount)}. Profit-lock triggers on "
            f"{base_res.profit_lock_rate:.1f}% of simulated paths to sweep gains into debt early. "
            f"Drift deadband (+/-{int(deadband_pct * 100)}%) keeps average rebalances to {base_res.avg_rebalances:.1f}."
        )
    else:
        gap = max(0.0, base_res.target_amount - base_res.median_wealth)
        est_topup = int(np.ceil((gap / max(1, params.horizon_months)) / 50.0) * 50)
        rec_title = "GoalShield Recommendation: Shortfall Alert"
        rec_text = (
            f"Funding probability is {base_res.funding_prob:.1f}% (below the 85% comfort threshold). "
            f"Instead of adding equity risk close to the deadline, consider adding roughly "
            f"{format_inr(est_topup)}/month to SIP or extending the goal horizon by 2-3 months."
        )

    st.markdown(
        f"""
        <div class="gs-card">
            <div class="gs-card-title">{rec_title}</div>
            <div class="gs-card-body">{rec_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.markdown("#### Ending Wealth Distribution")
        fig1, ax1 = plt.subplots(figsize=(6.8, 4.0))
        ax1.hist(base_res.ending_wealth / 1000.0, bins=55, color="#00d09c", alpha=0.82, edgecolor="none")
        ax1.axvline(
            base_res.target_amount / 1000.0,
            color="#ef4444",
            linestyle="--",
            linewidth=2.0,
            label=f"Target ({format_inr(base_res.target_amount)})",
        )
        ax1.axvline(
            base_res.p05 / 1000.0,
            color="#f59e0b",
            linestyle=":",
            linewidth=1.8,
            label=f"5th Pct ({format_inr(base_res.p05)})",
        )
        ax1.set_xlabel("Ending Wealth (Rs. Thousands)")
        ax1.set_ylabel("Simulated Paths")
        ax1.legend(frameon=False, fontsize=8.5)
        style_axes(ax1)
        st.pyplot(fig1)

    with col_right:
        st.markdown("#### Sample Trajectory Paths (50 Paths)")
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
        months_axis = np.arange(params.horizon_months + 1)
        for path in base_res.wealth_paths_sample:
            ax2.plot(months_axis, path / 1000.0, color="#64748b", alpha=0.22, linewidth=0.9)
        ax2.axhline(
            base_res.target_amount / 1000.0,
            color="#ef4444",
            linestyle="--",
            linewidth=1.8,
            label="Target",
        )
        ax2.set_xlabel("Month")
        ax2.set_ylabel("Portfolio Value (Rs. Thousands)")
        ax2.legend(frameon=False, fontsize=8.5)
        style_axes(ax2)
        st.pyplot(fig2)

    st.markdown('<div class="gs-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### Allocation Glide Path")
    fig_w, ax_w = plt.subplots(figsize=(10.5, 2.5))
    m_idx = np.arange(1, params.horizon_months + 1)
    ax_w.bar(m_idx, weights * 100.0, color="#00d09c", alpha=0.85, label="Equity (%)")
    ax_w.bar(m_idx, (1.0 - weights) * 100.0, bottom=weights * 100.0, color="#334155", alpha=0.75, label="Debt (%)")
    ax_w.set_xlabel("Month")
    ax_w.set_ylabel("Weight (%)")
    ax_w.set_ylim(0, 100)
    ax_w.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    style_axes(ax_w)
    st.pyplot(fig_w)


# TAB 2: Scenario Stress-Test
with tab_stress:
    st.markdown("#### Macro Shock & Policy Comparison (Common Random Numbers)")
    summaries, _ = run_stress_matrix(params=params, target_weights=weights, n_sims=n_sims, seed=42)

    table_rows = [
        {
            "Scenario": s.name,
            "Target": format_inr(s.target_amount),
            "Funding Prob": f"{s.funding_prob:.1f}%",
            "Median Wealth": format_inr(s.median_wealth),
            "5% CVaR": format_inr(s.cvar_05),
            "Profit-Lock Rate": f"{s.profit_lock_rate:.1f}%",
            "Avg Rebalances": f"{s.avg_rebalances:.1f}",
        }
        for s in summaries
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    fig_s, ax_s = plt.subplots(figsize=(10.2, 3.8))
    labels = [s.name for s in summaries]
    probs = [s.funding_prob for s in summaries]
    colors = ["#00d09c" if p >= 80 else "#f59e0b" if p >= 55 else "#ef4444" for p in probs]
    bars = ax_s.barh(labels[::-1], probs[::-1], color=colors[::-1], height=0.55)
    ax_s.set_xlim(0, 105)
    ax_s.set_xlabel("Funding Probability (%)")
    for bar, val in zip(bars, probs[::-1]):
        ax_s.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.8)
    style_axes(ax_s)
    st.pyplot(fig_s)

    st.markdown('<div class="gs-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### Deadband Turnover Analysis")
    db_rows = compare_deadband_impact(params=params, target_weights=weights, n_sims=n_sims, seed=42)
    st.dataframe(
        [
            {
                "Policy": r.name,
                "Funding Prob": f"{r.funding_prob:.1f}%",
                "Median Wealth": format_inr(r.median_wealth),
                "5% CVaR": format_inr(r.cvar_05),
                "Avg Rebalances": f"{r.avg_rebalances:.1f}",
            }
            for r in db_rows
        ],
        use_container_width=True,
        hide_index=True,
    )


# TAB 3: Methodology
with tab_method:
    st.markdown("#### Quantitative Framework")
    st.markdown(
        """
        GoalShield models a retail financial goal as a **short-dated liability** rather than an open-ended return maximization problem.

        **1. Objective Function**
        Instead of targeting point-estimate CAGR, the engine evaluates policies on **Funding Probability** $P(W_T \\ge G_T)$
        subject to a downside tail floor (**5% Conditional Value at Risk / Expected Shortfall**).

        **2. Return Dynamics & Fat Tails**
        Monthly equity returns are drawn from a variance-scaled **Student-t distribution** (`df=5` by default):
        - Scaling factor: $\\sqrt{(\\nu - 2) / \\nu}$ so realized volatility matches annualized target $\\sigma / \\sqrt{12}$.
        - Captures heavier drawdown tails than a Gaussian assumption without inflating baseline variance.

        **3. Rebalance Deadband (No-Trade Zone)**
        Portfolio weights drift with realized returns. A rebalance is triggered only when $|w_t - w_t^*| > \\delta$
        (default $\\delta = 5\\%$), reducing unnecessary turnover, exit-load friction, and short-term capital gains drag.

        **4. Optimal Stopping (Profit-Lock)**
        At each month $t$, the engine computes the minimum corpus required to fund the inflation-adjusted target $G_T$
        purely via debt returns and remaining SIPs (scaled by a safety buffer). Once a path crosses this threshold,
        equity exposure is swept to debt to protect the goal date from late-horizon drawdowns.

        **5. Deterministic / AI Separation (SEBI Boundary)**
        All calculations execute deterministically in `monte_carlo.py` and `stress_tests.py`. Any downstream LLM layer
        only parses natural-language inputs and explains verified numerical trade-offs—never executing unconsented trades.
        """
    )
