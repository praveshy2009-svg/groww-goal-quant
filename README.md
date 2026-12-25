# GoalShield: Goal-as-a-Liability Simulation Engine

A stochastic Monte Carlo engine and interactive simulator designed for short-dated retail financial goals (6–60 months). Built as part of a product and quantitative architecture prototype for goal-first investing.

## Overview

Traditional retail calculators rely on point-estimate returns (e.g., flat 12% CAGR), which mask sequence-of-returns risk and inflation drift on fixed purchase dates. GoalShield reframes a personal financial goal as a **short-dated liability**, optimizing for **Funding Probability** $P(W_T \ge G_T)$ while tracking downside tail exposure (**5% CVaR**).

## Key Features

- **Variance-Scaled Student-t Returns (`df=5`):** Models heavier equity drawdown tails than a normal distribution while keeping realized monthly volatility aligned with $\sigma / \sqrt{12}$.
- **Drift-Based Rebalance Deadband:** Tracks equity and debt buckets separately; rebalances trigger only when $\vert{}w_t - w_t^*\vert{} > \delta$ (default $\pm 5\%$), reducing unnecessary turnover and short-term tax friction.
- **Optimal Stopping (Profit-Locking):** Evaluates the minimum corpus required to fund the target purely via debt returns plus remaining SIPs. Once crossed, simulated paths sweep equity into debt to protect the goal date.
- **Stress-Test Matrix (Common Random Numbers):** Evaluates baseline, equity drawdown, early rally (with and without profit-lock), and Year-1 inflation shocks using shared random seeds so differences reflect policy rules rather than simulation noise.
- **Deterministic / AI Separation:** All math runs deterministically in Python/NumPy. Any natural-language interface layer only translates verified outputs and requires explicit user consent before execution.

## Repository Structure

```text
.
├── app.py              # Streamlit UI (Overview, Stress-Tests, Methodology)
├── monte_carlo.py      # Vectorized simulation engine, deadbands, and profit-lock logic
├── stress_tests.py     # Macro shock scenarios and deadband turnover analysis
├── requirements.txt    # Python dependencies
└── README.md           # Documentation
