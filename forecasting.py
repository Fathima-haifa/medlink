"""Predictive stockout intelligence using seasonal exponential smoothing."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

CRITICALITY_WEIGHTS = {
    "Critical": 1.6,
    "High": 1.25,
    "Normal": 1.0,
}

# Days-of-stock thresholds per medicine criticality (critical medicines escalate sooner)
RISK_THRESHOLDS = {
    "Critical": {"Critical": 5.5, "High": 9.0, "Medium": 14.0},
    "High": {"Critical": 3.5, "High": 6.5, "Medium": 10.5},
    "Normal": {"Critical": 2.5, "High": 4.5, "Medium": 8.0},
}

RISK_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Safe": 3}


def forecast_daily_series(
    history_df: pd.DataFrame,
    reference_date: date,
    horizon_days: int = 30,
    demand_multiplier: float = 1.0,
    alpha: float = 0.28,
    beta: float = 0.08,
    damping: float = 0.85,
) -> pd.DataFrame:
    """Forecast daily demand with weekday seasonality, damped trend, and confidence band.

    Parameters
    ----------
    history_df : DataFrame with columns ['date', 'units_consumed'] sorted by date.
    reference_date : First date to forecast (today).
    horizon_days : Number of future days to project.
    demand_multiplier : Multiplier for What-If demand spike simulation (e.g. 1.3 for +30%).
    """
    df = history_df.sort_values("date").copy()
    dates = pd.to_datetime(df["date"])
    y = df["units_consumed"].astype(float).to_numpy()
    weekdays = dates.dt.weekday.to_numpy()

    if len(y) == 0 or float(np.sum(y)) == 0.0:
        future_dates = [reference_date + timedelta(days=i) for i in range(horizon_days)]
        return pd.DataFrame(
            {
                "date": [d.isoformat() for d in future_dates],
                "weekday": [d.strftime("%a") for d in future_dates],
                "forecast_units": np.zeros(horizon_days),
                "lower_units": np.zeros(horizon_days),
                "upper_units": np.zeros(horizon_days),
                "cumulative_forecast": np.zeros(horizon_days),
                "cumulative_lower": np.zeros(horizon_days),
                "cumulative_upper": np.zeros(horizon_days),
            }
        )

    # Estimate weekday seasonality indices normalized to mean 1.0
    overall_mean = max(1e-6, float(np.mean(y)))
    seasonal = np.ones(7, dtype=float)
    for wd in range(7):
        mask = weekdays == wd
        if np.any(mask):
            seasonal[wd] = float(np.mean(y[mask])) / overall_mean
    seasonal = np.clip(seasonal, 0.45, 1.75)
    seasonal /= float(np.mean(seasonal))

    # Deseasonalize and apply Holt's damped trend exponential smoothing
    deseason = y / seasonal[weekdays]
    init_window = min(14, len(deseason))
    level = float(np.mean(deseason[:init_window]))
    trend = 0.0
    fitted_errors: List[float] = []

    for idx, obs in enumerate(deseason):
        one_step_deseason = max(0.0, level + damping * trend)
        one_step_raw = one_step_deseason * seasonal[weekdays[idx]]
        fitted_errors.append(float(y[idx] - one_step_raw))

        prev_level = level
        level = alpha * obs + (1.0 - alpha) * (level + damping * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * damping * trend

    # Use recent residual standard deviation for prediction interval
    recent_err = np.array(fitted_errors[-30:], dtype=float)
    sigma = float(np.std(recent_err)) if len(recent_err) > 1 else max(0.25, 0.2 * level)
    sigma = max(sigma, 0.15 * max(level, 0.5))

    rows = []
    cum_f = 0.0
    cum_l = 0.0
    cum_u = 0.0
    phi_cum = 0.0

    for h in range(1, horizon_days + 1):
        f_date = reference_date + timedelta(days=h - 1)
        phi_cum += damping ** h
        base_level = max(0.05, level + phi_cum * trend)
        s_idx = seasonal[f_date.weekday()]
        mean_hat = max(0.0, base_level * s_idx * demand_multiplier)

        # Interval widens modestly with sqrt of horizon (capped to keep band interpretable)
        spread = 1.28 * sigma * demand_multiplier * (1.0 + 0.08 * np.sqrt(h - 1))
        low_hat = max(0.0, mean_hat - spread)
        high_hat = max(mean_hat, mean_hat + spread)

        cum_f += mean_hat
        cum_l += low_hat
        cum_u += high_hat

        rows.append(
            {
                "date": f_date.isoformat(),
                "weekday": f_date.strftime("%a"),
                "forecast_units": round(mean_hat, 3),
                "lower_units": round(low_hat, 3),
                "upper_units": round(high_hat, 3),
                "cumulative_forecast": round(cum_f, 3),
                "cumulative_lower": round(cum_l, 3),
                "cumulative_upper": round(cum_u, 3),
            }
        )

    return pd.DataFrame(rows)


def _depletion_days(stock: float, daily_rates: np.ndarray) -> float:
    """Compute fractional days until stock reaches zero given daily demand array."""
    if stock <= 0:
        return 0.0
    if len(daily_rates) == 0 or float(np.sum(daily_rates)) <= 0:
        return 999.0

    remaining = float(stock)
    for idx, rate in enumerate(daily_rates):
        if rate <= 0:
            continue
        if remaining <= rate:
            return round(idx + (remaining / rate), 2)
        remaining -= rate

    # Extrapolate past horizon using tail 7-day average
    tail_avg = float(np.mean(daily_rates[-7:]))
    if tail_avg <= 1e-6:
        return 999.0
    return round(len(daily_rates) + (remaining / tail_avg), 2)


def classify_risk(days_left: float, criticality: str) -> str:
    """Classify stockout risk while weighting critical medicines more strictly."""
    thresh = RISK_THRESHOLDS.get(criticality, RISK_THRESHOLDS["Normal"])
    if days_left <= thresh["Critical"]:
        return "Critical"
    if days_left <= thresh["High"]:
        return "High"
    if days_left <= thresh["Medium"]:
        return "Medium"
    return "Safe"


def compute_urgency_score(days_left: float, criticality: str) -> float:
    """Compute a 0-100 urgency score combining days remaining and medicine criticality."""
    weight = CRITICALITY_WEIGHTS.get(criticality, 1.0)
    raw = (12.0 / max(days_left, 0.5)) * 18.0 * weight
    return round(min(100.0, max(0.0, raw)), 1)


def compute_stockout_risks(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    reference_date: date,
    demand_spike_pct: float = 0.0,
    closed_facilities: Optional[Iterable[str]] = None,
    horizon_days: int = 45,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], pd.DataFrame]]:
    """Evaluate stockout risk across every active (facility, medicine) pair.

    Returns (risk_summary_df, forecast_curves_dict).
    """
    closed_set = set(closed_facilities or [])
    demand_mult = max(0.1, 1.0 + demand_spike_pct / 100.0)

    # If a facility is closed, neighbouring open clinics absorb mild spillover demand (+10% per closed facility, max +35%)
    spillover_mult = 1.0 + min(0.35, 0.10 * len(closed_set))
    effective_mult = demand_mult * spillover_mult

    stock_map = (
        batches_df.groupby(["facility_id", "medicine_id"])["quantity"]
        .sum()
        .to_dict()
    )

    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")

    grouped_consumption = {
        key: grp for key, grp in consumption_df.groupby(["facility_id", "medicine_id"])
    }

    summary_rows = []
    forecast_curves: Dict[Tuple[str, str], pd.DataFrame] = {}

    for fid, fac in fac_lookup.items():
        if fid in closed_set:
            continue
        for mid, med in med_lookup.items():
            # Non-cold-chain facilities do not stock cold-chain medicines
            if med["cold_chain"] and not fac["cold_chain_capable"]:
                continue

            hist = grouped_consumption.get((fid, mid))
            if hist is None or hist.empty:
                continue

            curve = forecast_daily_series(
                hist,
                reference_date=reference_date,
                horizon_days=horizon_days,
                demand_multiplier=effective_mult,
            )
            forecast_curves[(fid, mid)] = curve

            current_stock = int(stock_map.get((fid, mid), 0))
            mean_rates = curve["forecast_units"].to_numpy()
            upper_rates = curve["upper_units"].to_numpy()
            lower_rates = curve["lower_units"].to_numpy()

            days_left = _depletion_days(current_stock, mean_rates)
            days_left_pessimistic = _depletion_days(current_stock, upper_rates)
            days_left_optimistic = _depletion_days(current_stock, lower_rates)

            avg_daily_7d = round(float(np.mean(mean_rates[:7])), 2)
            avg_daily_14d = round(float(np.mean(mean_rates[:14])), 2)

            if days_left < 999.0:
                stockout_date = (reference_date + timedelta(days=int(round(days_left)))).isoformat()
            else:
                stockout_date = None

            risk_level = classify_risk(days_left, med["criticality"])
            urgency = compute_urgency_score(days_left, med["criticality"])

            summary_rows.append(
                {
                    "facility_id": fid,
                    "facility_name": fac["name"],
                    "facility_short": fac["short_name"],
                    "facility_type": fac["facility_type"],
                    "medicine_id": mid,
                    "medicine_name": med["name"],
                    "category": med["category"],
                    "unit": med["unit"],
                    "criticality": med["criticality"],
                    "unit_cost": float(med["unit_cost"]),
                    "cold_chain": bool(med["cold_chain"]),
                    "current_stock": current_stock,
                    "avg_daily_demand": avg_daily_7d,
                    "avg_daily_demand_14d": avg_daily_14d,
                    "days_of_stock_left": days_left,
                    "days_left_min": days_left_pessimistic,
                    "days_left_max": days_left_optimistic,
                    "predicted_stockout_date": stockout_date,
                    "risk_level": risk_level,
                    "urgency_score": urgency,
                }
            )

    risk_df = pd.DataFrame(summary_rows)
    if not risk_df.empty:
        risk_df["_risk_rank"] = risk_df["risk_level"].map(RISK_ORDER)
        risk_df = risk_df.sort_values(
            ["_risk_rank", "days_of_stock_left", "urgency_score"],
            ascending=[True, True, False],
        ).drop(columns=["_risk_rank"]).reset_index(drop=True)

    return risk_df, forecast_curves
