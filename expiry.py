"""Batch-level medicine expiry intelligence using FEFO (First-Expired, First-Out)."""

from __future__ import annotations

from datetime import date
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


def _daily_rate_at_day(curve: Optional[pd.DataFrame], day_offset: int) -> float:
    """Return forecasted consumption rate for day_offset >= 0, extrapolating via tail average."""
    if curve is None or curve.empty:
        return 0.0
    rates = curve["forecast_units"].to_numpy()
    if day_offset < len(rates):
        return float(rates[day_offset])
    # Repeat weekly pattern from last 7 days when extrapolating past forecast horizon
    tail = rates[-7:] if len(rates) >= 7 else rates
    return float(tail[day_offset % len(tail)])


def analyze_batch_expiry(
    batches_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    forecast_curves: Dict[Tuple[str, str], pd.DataFrame],
    reference_date: date,
    closed_facilities: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Simulate FEFO consumption per (facility, medicine) and flag expiring wastage.

    Returns a DataFrame with one row per batch including:
    expected_consumed_before_expiry, predicted_wasted_units, predicted_wasted_value,
    expiry_risk, and recommended_action ('Use first', 'Transfer', 'Return to supplier', 'Hold (Safe)').
    """
    closed_set = set(closed_facilities or [])
    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")

    df = batches_df.copy()
    df["expiry_dt"] = pd.to_datetime(df["expiry_date"]).dt.date
    df["days_to_expiry"] = df["expiry_dt"].apply(lambda d: (d - reference_date).days)

    rows = []
    for (fid, mid), grp in df.groupby(["facility_id", "medicine_id"]):
        fac = fac_lookup.get(fid, {})
        med = med_lookup.get(mid, {})
        curve = forecast_curves.get((fid, mid))
        is_closed = fid in closed_set

        # Sort batches FEFO: earliest expiry first
        ordered = grp.sort_values("days_to_expiry").to_dict("records")
        max_horizon = max(1, max(int(b["days_to_expiry"]) for b in ordered))
        max_horizon = min(max_horizon, 365)

        remaining = [float(b["quantity"]) for b in ordered]
        consumed_by_batch = [0.0 for _ in ordered]

        if not is_closed:
            for day_idx in range(max_horizon):
                demand = _daily_rate_at_day(curve, day_idx)
                if demand <= 0:
                    continue
                for b_idx, batch in enumerate(ordered):
                    # Batch can only be consumed strictly before expiry day
                    if day_idx >= int(batch["days_to_expiry"]):
                        continue
                    if remaining[b_idx] <= 0:
                        continue
                    take = min(remaining[b_idx], demand)
                    remaining[b_idx] -= take
                    consumed_by_batch[b_idx] += take
                    demand -= take
                    if demand <= 1e-6:
                        break

        total_batches = len(ordered)
        for b_idx, batch in enumerate(ordered):
            qty = int(batch["quantity"])
            days_exp = int(batch["days_to_expiry"])
            consumed = round(min(float(qty), consumed_by_batch[b_idx]), 1)
            wasted = max(0, int(round(qty - consumed)))
            unit_cost = float(med.get("unit_cost", batch.get("unit_cost", 0.0)))
            wasted_val = round(wasted * unit_cost, 2)

            if days_exp <= 0:
                expiry_risk = "Expired"
                action = "Return to supplier"
            elif wasted > 0:
                if days_exp < 10 or is_closed:
                    expiry_risk = "Critical"
                    action = "Return to supplier"
                else:
                    expiry_risk = "High" if days_exp <= 25 else "Medium"
                    action = "Transfer" if wasted >= 3 else "Use first"
            elif days_exp <= 35 or (total_batches > 1 and b_idx == 0 and days_exp <= 60):
                expiry_risk = "Watch"
                action = "Use first"
            else:
                expiry_risk = "Safe"
                action = "Hold (Safe)"

            rows.append(
                {
                    "batch_id": batch["batch_id"],
                    "facility_id": fid,
                    "facility_name": fac.get("name", fid),
                    "facility_short": fac.get("short_name", fid),
                    "medicine_id": mid,
                    "medicine_name": med.get("name", mid),
                    "unit": med.get("unit", "units"),
                    "criticality": med.get("criticality", "Normal"),
                    "cold_chain": bool(med.get("cold_chain", False)),
                    "quantity": qty,
                    "expiry_date": batch["expiry_date"],
                    "days_to_expiry": days_exp,
                    "unit_cost": unit_cost,
                    "expected_consumed_before_expiry": consumed,
                    "predicted_wasted_units": wasted,
                    "predicted_wasted_value": wasted_val,
                    "expiry_risk": expiry_risk,
                    "recommended_action": action,
                    "shared_for_network": bool(batch.get("shared_for_network", True)),
                }
            )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["predicted_wasted_units", "days_to_expiry"],
            ascending=[False, True],
        ).reset_index(drop=True)
    return result
