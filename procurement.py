"""Intelligent procurement planning with transfer-first evaluation."""

from __future__ import annotations

from datetime import date
import math
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

SAFETY_DAYS_BY_CRITICALITY = {
    "Critical": 7,
    "High": 5,
    "Normal": 3,
}

ORDER_CYCLE_DAYS = 21


def compute_procurement_plan(
    risk_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    incoming_orders_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    forecast_curves: Dict[Tuple[str, str], pd.DataFrame],
    reference_date: date,
    supplier_delay_days: int = 0,
    closed_facilities: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compute reorder point, order quantity, and transfer-vs-buy recommendation."""
    closed_set = set(closed_facilities or [])
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")

    inc_df = incoming_orders_df.copy()
    if not inc_df.empty:
        inc_df["arrival_dt"] = pd.to_datetime(inc_df["expected_arrival_date"]).dt.date
        inc_df["days_to_arrival"] = inc_df["arrival_dt"].apply(
            lambda d: max(1, (d - reference_date).days + supplier_delay_days)
        )

    rows = []
    for _, r in risk_df.iterrows():
        fid = r["facility_id"]
        mid = r["medicine_id"]
        if fid in closed_set:
            continue

        med = med_lookup.get(mid, {})
        base_lead = int(med.get("supplier_lead_time_days", 5))
        eff_lead = max(1, base_lead + int(supplier_delay_days))
        safety_days = SAFETY_DAYS_BY_CRITICALITY.get(r["criticality"], 4)

        curve = forecast_curves.get((fid, mid))
        if curve is not None and not curve.empty:
            lt_slice = curve["forecast_units"].iloc[: min(eff_lead, len(curve))]
            lead_time_demand = float(lt_slice.sum())
            if eff_lead > len(curve):
                tail = float(curve["forecast_units"].iloc[-7:].mean())
                lead_time_demand += tail * (eff_lead - len(curve))
        else:
            lead_time_demand = float(r["avg_daily_demand"]) * eff_lead

        avg_daily = float(r["avg_daily_demand"])
        safety_stock = max(2, int(math.ceil(avg_daily * safety_days)))
        reorder_point = round(lead_time_demand + safety_stock, 1)

        # Incoming orders
        if not inc_df.empty:
            sub_inc = inc_df[(inc_df["facility_id"] == fid) & (inc_df["medicine_id"] == mid)]
        else:
            sub_inc = pd.DataFrame()

        incoming_qty = int(sub_inc["quantity"].sum()) if not sub_inc.empty else 0
        earliest_po_days = int(sub_inc["days_to_arrival"].min()) if not sub_inc.empty else None

        current_stock = int(r["current_stock"])
        inv_position = current_stock + incoming_qty
        target_level = round(avg_daily * ORDER_CYCLE_DAYS + safety_stock, 1)

        needs_order = (inv_position <= reorder_point) or (float(r["days_of_stock_left"]) <= eff_lead + 1.5)
        raw_order_qty = max(0, int(math.ceil(target_level - inv_position))) if needs_order else 0

        # Transfer-first evaluation
        best_transfer = None
        if proposals_df is not None and not proposals_df.empty:
            matches = proposals_df[
                (proposals_df["recipient_id"] == fid) & (proposals_df["medicine_id"] == mid)
            ]
            if not matches.empty:
                best_transfer = matches.iloc[0]

        unit_cost = float(r["unit_cost"])
        if best_transfer is not None:
            t_qty = int(best_transfer["transfer_qty"])
            eta_min = int(best_transfer["eta_minutes"])
            courier_cost = round(150.0 + float(best_transfer["distance_km"]) * 18.0, 2)
            # Buying equivalent units + 12% urgent expedite fee when stockout is imminent
            urgent_mult = 1.12 if float(r["days_of_stock_left"]) < eff_lead else 1.0
            buy_cost_equiv = round(t_qty * unit_cost * urgent_mult, 2)
            transfer_cheaper_faster = (eta_min < eff_lead * 24 * 60) and (courier_cost < buy_cost_equiv)

            if transfer_cheaper_faster and (raw_order_qty == 0 or t_qty >= raw_order_qty * 0.6):
                strategy = "Network Transfer First"
                recommended_po_qty = max(0, raw_order_qty - t_qty)
            elif transfer_cheaper_faster:
                strategy = "Transfer Now + Supplier PO"
                recommended_po_qty = max(0, raw_order_qty - t_qty)
            else:
                strategy = "Place Supplier PO" if raw_order_qty > 0 else "Healthy"
                recommended_po_qty = raw_order_qty
        else:
            t_qty = 0
            courier_cost = 0.0
            buy_cost_equiv = round(raw_order_qty * unit_cost, 2)
            strategy = "Place Supplier PO" if raw_order_qty > 0 else "Healthy"
            recommended_po_qty = raw_order_qty

        po_cost = round(recommended_po_qty * unit_cost, 2)
        net_savings_via_transfer = (
            round(max(0.0, buy_cost_equiv - courier_cost + float(best_transfer["wastage_avoided_value"])), 2)
            if best_transfer is not None
            else 0.0
        )

        rows.append(
            {
                "facility_id": fid,
                "facility_short": r["facility_short"],
                "medicine_id": mid,
                "medicine_name": r["medicine_name"],
                "unit": r["unit"],
                "criticality": r["criticality"],
                "current_stock": current_stock,
                "incoming_qty": incoming_qty,
                "earliest_po_days": earliest_po_days,
                "avg_daily_demand": avg_daily,
                "effective_lead_time_days": eff_lead,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "days_of_stock_left": float(r["days_of_stock_left"]),
                "risk_level": r["risk_level"],
                "strategy": strategy,
                "transfer_option_qty": t_qty,
                "transfer_donor": best_transfer["donor_short"] if best_transfer is not None else "-",
                "transfer_eta_min": int(best_transfer["eta_minutes"]) if best_transfer is not None else None,
                "recommended_po_qty": int(recommended_po_qty),
                "estimated_po_cost": po_cost,
                "transfer_vs_buy_savings": net_savings_via_transfer,
            }
        )

    plan_df = pd.DataFrame(rows)
    if not plan_df.empty:
        strategy_rank = {
            "Network Transfer First": 0,
            "Transfer Now + Supplier PO": 1,
            "Place Supplier PO": 2,
            "Healthy": 3,
        }
        plan_df["_srank"] = plan_df["strategy"].map(strategy_rank).fillna(4)
        plan_df = plan_df.sort_values(
            ["_srank", "days_of_stock_left"], ascending=[True, True]
        ).drop(columns=["_srank"]).reset_index(drop=True)
    return plan_df
