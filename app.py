import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Groww Goal-First Quant Simulator", layout="wide")

st.title("🎯 Goal-as-a-Liability: Quant Funding Simulator")
st.caption("Interactive Monte Carlo stress-test for Aarav's 24-month bike goal (PMx 2027 Round 1)")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Goal & Cashflow Inputs")
start_corpus = st.sidebar.number_input("Starting Savings (₹)", value=40000, step=5000)
monthly_sip = st.sidebar.slider("Monthly SIP (₹)", 1000, 10000, 3000, step=250)
bike_price = st.sidebar.number_input("Bike Price Today (₹)", value=120000, step=5000)
inflation = st.sidebar.slider("Annual Inflation (%)", 2.0, 15.0, 5.0, step=0.5) / 100

st.sidebar.header("2. Allocation & Risk Controls")
w_eq_y1 = st.sidebar.slider("Year 1 Equity Weight (%)", 0, 100, 35, step=5) / 100
w_eq_y2_h1 = st.sidebar.slider("Months 13–18 Equity (%)", 0, 100, 20, step=5) / 100
w_eq_y2_h2 = st.sidebar.slider("Months 19–24 Equity (%)", 0, 100, 0, step=5) / 100

st.sidebar.header("3. Macro Shock Stress-Test")
shock_type = st.sidebar.selectbox(
    "Apply Scenario",
    ["None (Base Case)", "Month 18 Dip (-15%)", "Month 12 Rally (+25%)", "Year 1 Inflation Shock (10%)"]
)
fat_tails = st.sidebar.checkbox("Use Fat-Tail Distribution (Student-t)", value=True)

# --- CALCULATIONS ---
np.random.seed(42)
N_SIMS = 10_000
MONTHS = 24

if shock_type == "Year 1 Inflation Shock (10%)":
    target = bike_price * 1.10 * (1 + inflation)
else:
    target = bike_price * ((1 + inflation) ** 2)

r_debt_m = (1 + 0.07) ** (1/12) - 1
mu_eq_m = (1 + 0.12) ** (1/12) - 1
sig_eq_m = 0.18 / np.sqrt(12)

w_path = np.array([w_eq_y1]*12 + [w_eq_y2_h1]*6 + [w_eq_y2_h2]*6)
wealth = np.full(N_SIMS, float(start_corpus))

for m in range(MONTHS):
    if fat_tails:
        # Student-t with df=5 models realistic market crashes better than a bell curve
        eq_ret = mu_eq_m + sig_eq_m * np.random.standard_t(df=5, size=N_SIMS) * np.sqrt(3/5)
    else:
        eq_ret = np.random.normal(mu_eq_m, sig_eq_m, N_SIMS)

    if shock_type == "Month 18 Dip (-15%)" and (m + 1) == 18:
        eq_ret -= 0.15
    elif shock_type == "Month 12 Rally (+25%)" and (m + 1) == 12:
        eq_ret += 0.25

    port_ret = w_path[m] * eq_ret + (1 - w_path[m]) * r_debt_m
    wealth = wealth * (1 + port_ret) + monthly_sip

prob_hit = np.mean(wealth >= target) * 100
median_val = np.median(wealth)
cvar_95 = np.mean(wealth[wealth <= np.percentile(wealth, 5)])

# --- METRICS ROW ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Inflation-Adjusted Target", f"₹{target:,.0f}")
c2.metric("Funding Probability", f"{prob_hit:.1f}%")
c3.metric("Median Ending Wealth", f"₹{median_val:,.0f}")
c4.metric("Worst 5% Avg (CVaR)", f"₹{cvar_95:,.0f}")

# --- PLOT ---
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.hist(wealth / 1000, bins=60, color="#00B386", alpha=0.65, label="10,000 Simulated Futures")
ax.axvline(target / 1000, color="#D93025", linestyle="--", linewidth=2, label=f"Target: ₹{target:,.0f}")
ax.axvline(cvar_95 / 1000, color="#1F2937", linestyle=":", linewidth=1.8, label=f"5% CVaR: ₹{cvar_95:,.0f}")
ax.set_xlabel("Ending Corpus (₹ Thousands)")
ax.set_ylabel("Number of Futures")
ax.legend()
st.pyplot(fig)

st.caption("Assumptions: 7% Debt MF p.a., 12% Equity mean p.a., 18% volatility. Hypothetical educational simulation; not investment advice.")
