"""
monte_carlo.py
Stochastic goal-funding simulation engine with Student-t fat tails,
drift-based rebalance deadbands, and optimal-stopping profit locking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class GoalParams:
    start_corpus: float
    monthly_sip: float
    horizon_months: int
    current_price: float
    annual_inflation: float
    equity_mean_annual: float = 0.12
    equity_vol_annual: float = 0.18
    debt_return_annual: float = 0.07
    use_fat_tails: bool = True
    student_t_df: int = 5
    deadband_pct: float = 0.05
    profit_lock_enabled: bool = True
    profit_lock_buffer: float = 1.02


@dataclass(frozen=True)
class ShockSpec:
    """Optional deterministic macro shock applied at a specific month (1-indexed)."""
    equity_shock_month: Optional[int] = None
    equity_shock_pct: float = 0.0
    year1_inflation_override: Optional[float] = None


@dataclass(frozen=True)
class SimulationResult:
    target_amount: float
    ending_wealth: np.ndarray
    wealth_paths_sample: np.ndarray
    funding_prob: float
    median_wealth: float
    p05: float
    p25: float
    p75: float
    p95: float
    cvar_05: float
    mean_shortfall: float
    avg_rebalances: float
    profit_lock_rate: float


def compute_inflation_target(params: GoalParams, shock: Optional[ShockSpec] = None) -> float:
    """Compounds current goal price to horizon using baseline or Year-1 shocked inflation."""
    years = params.horizon_months / 12.0
    if shock and shock.year1_inflation_override is not None and years >= 1.0:
        remaining_years = years - 1.0
        return (
            params.current_price
            * (1.0 + shock.year1_inflation_override)
            * ((1.0 + params.annual_inflation) ** remaining_years)
        )
    return params.current_price * ((1.0 + params.annual_inflation) ** years)


def _discounted_debt_requirement(target: float, months_left: int, r_debt_m: float, monthly_sip: float) -> float:
    """
    Minimum corpus needed today to reach `target` purely via debt returns + future SIPs.
    Used as the optimal-stopping threshold for profit-locking.
    """
    if months_left <= 0:
        return target
    growth = (1.0 + r_debt_m) ** months_left
    fv_sips = monthly_sip * (growth - 1.0) / r_debt_m if r_debt_m > 0 else monthly_sip * months_left
    return max(0.0, (target - fv_sips) / growth)


def run_simulation(
    params: GoalParams,
    target_weights: np.ndarray,
    shock: Optional[ShockSpec] = None,
    n_sims: int = 10_000,
    seed: int = 42,
    sample_paths: int = 50,
) -> SimulationResult:
    """
    Runs vectorized Monte Carlo simulation across `n_sims` paths.

    Args:
        params: Goal, cashflow, and market assumptions.
        target_weights: Array of length `horizon_months` with target equity weights [0, 1].
        shock: Optional equity drawdown/rally or Year-1 inflation override.
        n_sims: Number of simulated future paths.
        seed: Random seed for reproducibility.
        sample_paths: Number of full paths retained for fan-chart plotting.
    """
    if len(target_weights) != params.horizon_months:
        raise ValueError(
            f"target_weights length ({len(target_weights)}) must match "
            f"horizon_months ({params.horizon_months})."
        )

    rng = np.random.default_rng(seed)
    m_total = params.horizon_months
    target = compute_inflation_target(params, shock)

    # Convert annual assumptions to monthly compounding / scaling
    mu_eq_m = (1.0 + params.equity_mean_annual) ** (1.0 / 12.0) - 1.0
    sig_eq_m = params.equity_vol_annual / np.sqrt(12.0)
    r_debt_m = (1.0 + params.debt_return_annual) ** (1.0 / 12.0) - 1.0

    # Student-t variance scaling so realized std matches sig_eq_m (requires df > 2)
    t_scale = np.sqrt((params.student_t_df - 2.0) / params.student_t_df) if params.student_t_df > 2 else 1.0

    # Track equity and debt buckets separately to enforce drift deadbands cleanly
    w0 = float(target_weights[0])
    eq_bucket = np.full(n_sims, params.start_corpus * w0, dtype=np.float64)
    debt_bucket = np.full(n_sims, params.start_corpus * (1.0 - w0), dtype=np.float64)

    locked = np.zeros(n_sims, dtype=bool)
    rebalance_counts = np.zeros(n_sims, dtype=np.float64)

    sample_n = min(sample_paths, n_sims)
    paths = np.empty((sample_n, m_total + 1), dtype=np.float64)
    paths[:, 0] = params.start_corpus

    for m in range(m_total):
        if params.use_fat_tails:
            z = rng.standard_t(df=params.student_t_df, size=n_sims) * t_scale
            eq_ret = mu_eq_m + sig_eq_m * z
        else:
            eq_ret = rng.normal(loc=mu_eq_m, scale=sig_eq_m, size=n_sims)

        if shock and shock.equity_shock_month == (m + 1):
            eq_ret = eq_ret + shock.equity_shock_pct

        # Floor single-month equity return at -95% to prevent negative asset values
        eq_ret = np.maximum(eq_ret, -0.95)

        # Apply monthly returns and route new SIP according to target weight (or debt if locked)
        eq_bucket *= (1.0 + eq_ret)
        debt_bucket *= (1.0 + r_debt_m)

        w_t = float(target_weights[m])
        eff_w = np.where(locked, 0.0, w_t)
        eq_bucket += params.monthly_sip * eff_w
        debt_bucket += params.monthly_sip * (1.0 - eff_w)

        total_w = eq_bucket + debt_bucket

        # Optimal stopping / profit-lock check
        if params.profit_lock_enabled:
            months_left = m_total - (m + 1)
            lock_threshold = (
                _discounted_debt_requirement(target, months_left, r_debt_m, params.monthly_sip)
                * params.profit_lock_buffer
            )
            newly_locked = (~locked) & (total_w >= lock_threshold)
            if np.any(newly_locked):
                debt_bucket[newly_locked] = total_w[newly_locked]
                eq_bucket[newly_locked] = 0.0
                locked[newly_locked] = True
                rebalance_counts[newly_locked] += 1.0

        # Rebalance deadband check on unlocked paths
        current_w = np.divide(eq_bucket, total_w, out=np.zeros_like(total_w), where=total_w > 0)
        needs_rebalance = (~locked) & (np.abs(current_w - w_t) > params.deadband_pct)
        if np.any(needs_rebalance):
            eq_bucket[needs_rebalance] = total_w[needs_rebalance] * w_t
            debt_bucket[needs_rebalance] = total_w[needs_rebalance] * (1.0 - w_t)
            rebalance_counts[needs_rebalance] += 1.0

        paths[:, m + 1] = total_w[:sample_n]

    ending_wealth = eq_bucket + debt_bucket
    p05, p25, p50, p75, p95 = np.percentile(ending_wealth, [5, 25, 50, 75, 95])
    tail_mask = ending_wealth <= p05
    cvar_05 = float(np.mean(ending_wealth[tail_mask])) if np.any(tail_mask) else float(p05)

    shortfalls = np.maximum(0.0, target - ending_wealth)
    mean_shortfall = float(np.mean(shortfalls))

    return SimulationResult(
        target_amount=float(target),
        ending_wealth=ending_wealth,
        wealth_paths_sample=paths,
        funding_prob=float(np.mean(ending_wealth >= target) * 100.0),
        median_wealth=float(p50),
        p05=float(p05),
        p25=float(p25),
        p75=float(p75),
        p95=float(p95),
        cvar_05=cvar_05,
        mean_shortfall=mean_shortfall,
        avg_rebalances=float(np.mean(rebalance_counts)),
        profit_lock_rate=float(np.mean(locked) * 100.0),
    )
