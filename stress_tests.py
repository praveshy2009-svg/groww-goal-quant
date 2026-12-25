"""
stress_tests.py
Deterministic macro shock scenarios and policy comparisons built on monte_carlo.py.
Used to evaluate glide-path resilience, optimal-stopping profit locking, and deadbands.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List
import numpy as np

from monte_carlo import GoalParams, ShockSpec, SimulationResult, run_simulation


@dataclass(frozen=True)
class ScenarioSummary:
    name: str
    target_amount: float
    funding_prob: float
    median_wealth: float
    p05: float
    cvar_05: float
    mean_shortfall: float
    avg_rebalances: float
    profit_lock_rate: float


def _to_summary(name: str, res: SimulationResult) -> ScenarioSummary:
    return ScenarioSummary(
        name=name,
        target_amount=res.target_amount,
        funding_prob=res.funding_prob,
        median_wealth=res.median_wealth,
        p05=res.p05,
        cvar_05=res.cvar_05,
        mean_shortfall=res.mean_shortfall,
        avg_rebalances=res.avg_rebalances,
        profit_lock_rate=res.profit_lock_rate,
    )


def build_default_scenarios(params: GoalParams, topup_sip_delta: float = 350.0) -> List[dict]:
    """
    Constructs a horizon-aware list of stress tests.
    Automatically scales shock months if the user picks a custom horizon != 24 months.
    """
    m_total = params.horizon_months
    dip_month = max(1, min(m_total - 1, int(round(m_total * 0.75))))
    rally_month = max(1, min(m_total - 2, int(round(m_total * 0.50))))

    params_no_lock = replace(params, profit_lock_enabled=False)
    params_with_lock = replace(params, profit_lock_enabled=True)
    params_topup = replace(params, monthly_sip=params.monthly_sip + topup_sip_delta)

    return [
        {
            "name": "Base Glide Path",
            "params": params_with_lock,
            "shock": None,
        },
        {
            "name": f"M{dip_month} Equity Dip (-15%)",
            "params": params_with_lock,
            "shock": ShockSpec(equity_shock_month=dip_month, equity_shock_pct=-0.15),
        },
        {
            "name": f"M{rally_month} Rally (+25%, Hold)",
            "params": params_no_lock,
            "shock": ShockSpec(equity_shock_month=rally_month, equity_shock_pct=0.25),
        },
        {
            "name": f"M{rally_month} Rally (+25%, Profit-Lock)",
            "params": params_with_lock,
            "shock": ShockSpec(equity_shock_month=rally_month, equity_shock_pct=0.25),
        },
        {
            "name": "Inflation 10% (Base SIP)",
            "params": params_with_lock,
            "shock": ShockSpec(year1_inflation_override=0.10),
        },
        {
            "name": f"Inflation 10% (+Rs.{int(topup_sip_delta)} SIP)",
            "params": params_topup,
            "shock": ShockSpec(year1_inflation_override=0.10),
        },
    ]


def run_stress_matrix(
    params: GoalParams,
    target_weights: np.ndarray,
    n_sims: int = 10_000,
    seed: int = 42,
    topup_sip_delta: float = 350.0,
) -> tuple[List[ScenarioSummary], Dict[str, SimulationResult]]:
    """
    Executes every scenario in the matrix with identical random seeds
    (Common Random Numbers) so differences reflect policy/shock effects, not noise.
    """
    configs = build_default_scenarios(params, topup_sip_delta=topup_sip_delta)
    summaries: List[ScenarioSummary] = []
    raw_results: Dict[str, SimulationResult] = {}

    for cfg in configs:
        res = run_simulation(
            params=cfg["params"],
            target_weights=target_weights,
            shock=cfg["shock"],
            n_sims=n_sims,
            seed=seed,
        )
        summaries.append(_to_summary(cfg["name"], res))
        raw_results[cfg["name"]] = res

    return summaries, raw_results


def compare_deadband_impact(
    params: GoalParams,
    target_weights: np.ndarray,
    n_sims: int = 10_000,
    seed: int = 42,
) -> List[ScenarioSummary]:
    """
    Compares monthly rebalancing (0% deadband) against the configured deadband
    and a wider 10% deadband to quantify turnover savings vs. funding odds.
    """
    bands = [
        ("Monthly Rebalance (0% Band)", 0.00),
        (f"Target Deadband (+/-{int(round(params.deadband_pct * 100))}%)", params.deadband_pct),
        ("Wide Deadband (+/-10%)", 0.10),
    ]
    out: List[ScenarioSummary] = []
    for label, band in bands:
        p = replace(params, deadband_pct=band)
        res = run_simulation(p, target_weights, n_sims=n_sims, seed=seed)
        out.append(_to_summary(label, res))
    return out
