"""AI & rule-based plain-English decision intelligence for MedLink."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd


def _get_gemini_api_key() -> Optional[str]:
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    return None


def _build_rule_based_options(
    risk_row: pd.Series,
    matching_proposals: pd.DataFrame,
    proc_row: Optional[pd.Series],
) -> List[Dict[str, Any]]:
    """Build 3 concrete ranked action options for the shortage."""
    unit = str(risk_row["unit"])
    unit_cost = float(risk_row["unit_cost"])
    days_left = float(risk_row["days_of_stock_left"])
    lead_days = int(proc_row["effective_lead_time_days"]) if proc_row is not None else 5
    rec_po_qty = int(proc_row["recommended_po_qty"]) if proc_row is not None else max(10, int(round(risk_row["avg_daily_demand"] * 14)))
    incoming_qty = int(proc_row["incoming_qty"]) if proc_row is not None else 0
    earliest_po_days = proc_row["earliest_po_days"] if proc_row is not None else None

    options: List[Dict[str, Any]] = []

    # Donor options (up to 2)
    if not matching_proposals.empty:
        for idx, prop in matching_proposals.head(2).iterrows():
            t_qty = int(prop["transfer_qty"])
            eta_min = int(prop["eta_minutes"])
            courier_cost = round(150.0 + float(prop["distance_km"]) * 18.0, 0)
            saved_val = float(prop["total_benefit_value"])
            wasted_units = int(prop["units_saved_from_expiry"])
            waste_note = (
                f" Rescues {wasted_units} {unit} that would expire unused."
                if wasted_units > 0
                else ""
            )
            options.append(
                {
                    "rank": len(options) + 1,
                    "title": f"Transfer {t_qty} {unit} from {prop['donor_short']}",
                    "summary": (
                        f"Covers {prop['days_of_supply_added']} days of demand via a {prop['distance_km']:.1f} km "
                        f"route (match score {prop['match_score']:.0f}/100).{waste_note}"
                    ),
                    "eta": f"{eta_min} mins",
                    "cost_impact": f"Courier ~₹{courier_cost:,.0f} | Saves ₹{saved_val:,.0f}",
                    "recommended": len(options) == 0,
                }
            )

    # Supplier / expedite option
    po_cost = round(max(rec_po_qty, 10) * unit_cost, 0)
    if incoming_qty > 0 and earliest_po_days is not None:
        eta_str = f"{int(earliest_po_days)} days (incoming PO)"
        summary = (
            f"Wait for or expedite {incoming_qty} {unit} already ordered "
            f"(arriving in {int(earliest_po_days)} days). "
            + ("Too slow alone — arrives after stock runs out." if int(earliest_po_days) > days_left else "Arrives just in time.")
        )
    else:
        eta_str = f"{lead_days} days"
        summary = (
            f"Order {max(rec_po_qty, 10)} {unit} from external supplier. "
            + ("Stock will run out before delivery arrives." if lead_days > days_left else "Arrives before depletion.")
        )

    options.append(
        {
            "rank": len(options) + 1,
            "title": "Expedite or place supplier purchase order",
            "summary": summary,
            "eta": eta_str,
            "cost_impact": f"Purchase ~₹{po_cost:,.0f}",
            "recommended": len(options) == 0,
        }
    )

    # Pad to 3 options if fewer than 2 donors were available
    if len(options) < 3:
        options.append(
            {
                "rank": len(options) + 1,
                "title": "Split micro-allocation + clinical conservation",
                "summary": (
                    f"Ration {risk_row['medicine_name']} strictly for urgent cases and request "
                    f"small buffer units from the nearest hospital hub until replenishment arrives."
                ),
                "eta": "Immediate (protocol)",
                "cost_impact": "₹0 direct spend (higher clinical strain)",
                "recommended": False,
            }
        )

    return options[:3]


def _rule_based_explanation(
    risk_row: pd.Series,
    all_risks_df: pd.DataFrame,
    matching_proposals: pd.DataFrame,
    proc_row: Optional[pd.Series],
) -> Dict[str, Any]:
    """Generate warm, plain-English decision explanation offline."""
    fac_short = str(risk_row["facility_short"])
    med_name = str(risk_row["medicine_name"])
    unit = str(risk_row["unit"])
    stock = int(risk_row["current_stock"])
    avg_d = float(risk_row["avg_daily_demand"])
    days_left = float(risk_row["days_of_stock_left"])
    stockout_date = risk_row.get("predicted_stockout_date") or "within the next month"
    med_id = str(risk_row["medicine_id"])

    headline = f"{fac_short} will run out of {med_name} in {days_left:.1f} days ({stockout_date})."

    # WHY
    inc_note = ""
    if proc_row is not None and int(proc_row["incoming_qty"]) > 0 and proc_row["earliest_po_days"] is not None:
        arr_days = int(proc_row["earliest_po_days"])
        if arr_days > days_left:
            inc_note = (
                f" An incoming supplier order of {int(proc_row['incoming_qty'])} {unit} is delayed "
                f"and won't arrive for {arr_days} days — leaving a {arr_days - days_left:.1f}-day gap."
            )
    why = (
        f"{fac_short} currently holds only {stock} {unit} while patient demand averages "
        f"{avg_d:.1f} {unit}/day (projected range {risk_row['days_left_min']:.1f}–{risk_row['days_left_max']:.1f} days left).{inc_note}"
    )

    # WHICH FACILITIES
    other_at_risk = all_risks_df[
        (all_risks_df["medicine_id"] == med_id)
        & (all_risks_df["facility_id"] != risk_row["facility_id"])
        & (all_risks_df["risk_level"].isin(["Critical", "High"]))
    ]["facility_short"].tolist()

    donor_names = matching_proposals["donor_short"].head(2).tolist() if not matching_proposals.empty else []
    affected_parts = [f"{fac_short} is directly at risk"]
    if other_at_risk:
        affected_parts.append(f"{', '.join(other_at_risk)} also running low on {med_name}")
    if donor_names:
        affected_parts.append(f"{', '.join(donor_names)} hold safe shareable surplus nearby")
    which_facilities = "; ".join(affected_parts) + "."

    # OPTIONS & BEST ACTION
    top_3 = _build_rule_based_options(risk_row, matching_proposals, proc_row)
    if not matching_proposals.empty:
        best = matching_proposals.iloc[0]
        waste_phrase = (
            f" and prevents {int(best['units_saved_from_expiry'])} {unit} from expiring unused"
            if int(best["units_saved_from_expiry"]) > 0
            else ""
        )
        best_action = (
            f"Approve a {int(best['transfer_qty'])}-{unit} transfer from {best['donor_short']} "
            f"({best['distance_km']:.1f} km, {int(best['eta_minutes'])} mins away). "
            f"This averts the stockout{waste_phrase}, saving ₹{float(best['total_benefit_value']):,.0f}."
        )
    else:
        best_action = (
            f"No nearby surplus is available right now. Place an expedited supplier order immediately "
            f"and activate conservation protocol at {fac_short}."
        )

    return {
        "source": "Offline Rule Engine",
        "headline": headline,
        "why": why,
        "which_facilities": which_facilities,
        "best_action": best_action,
        "top_3_options": top_3,
    }


def explain_risk_decision(
    risk_row: pd.Series,
    all_risks_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    procurement_df: Optional[pd.DataFrame] = None,
    use_gemini: bool = True,
) -> Dict[str, Any]:
    """Produce plain-English shortage explanation comparing top 3 options.

    Uses Gemini API when GEMINI_API_KEY or GOOGLE_API_KEY is present and use_gemini=True,
    falling back seamlessly to the deterministic rule engine offline.
    """
    fid = str(risk_row["facility_id"])
    mid = str(risk_row["medicine_id"])

    if proposals_df is not None and not proposals_df.empty:
        matching_proposals = proposals_df[
            (proposals_df["recipient_id"] == fid) & (proposals_df["medicine_id"] == mid)
        ].sort_values("match_score", ascending=False)
    else:
        matching_proposals = pd.DataFrame()

    proc_row = None
    if procurement_df is not None and not procurement_df.empty:
        sub_proc = procurement_df[
            (procurement_df["facility_id"] == fid) & (procurement_df["medicine_id"] == mid)
        ]
        if not sub_proc.empty:
            proc_row = sub_proc.iloc[0]

    fallback = _rule_based_explanation(risk_row, all_risks_df, matching_proposals, proc_row)

    api_key = _get_gemini_api_key() if use_gemini else None
    if not api_key:
        return fallback

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt_context = {
            "facility": str(risk_row["facility_name"]),
            "medicine": str(risk_row["medicine_name"]),
            "criticality": str(risk_row["criticality"]),
            "current_stock": int(risk_row["current_stock"]),
            "unit": str(risk_row["unit"]),
            "avg_daily_demand": float(risk_row["avg_daily_demand"]),
            "days_left": float(risk_row["days_of_stock_left"]),
            "predicted_stockout_date": str(risk_row.get("predicted_stockout_date")),
            "donor_proposals": matching_proposals[
                [
                    "donor_short",
                    "transfer_qty",
                    "distance_km",
                    "eta_minutes",
                    "units_saved_from_expiry",
                    "total_benefit_value",
                ]
            ]
            .head(2)
            .to_dict("records")
            if not matching_proposals.empty
            else [],
            "baseline_options": fallback["top_3_options"],
        }
        prompt = (
            "You are a warm, practical pharmacy supply coordinator writing for clinic staff. "
            "Given this JSON situation, return ONLY valid JSON with keys: "
            "headline, why, which_facilities, best_action, top_3_options (list of 3 objects with rank, title, summary, eta, cost_impact, recommended). "
            "Keep sentences plain, human, and specific with exact numbers. No buzzwords.\n\n"
            + json.dumps(prompt_context)
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        raw_text = (resp.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").removeprefix("json").strip()
        parsed = json.loads(raw_text)
        if all(k in parsed for k in ("headline", "why", "which_facilities", "best_action", "top_3_options")):
            parsed["source"] = "Gemini API"
            return parsed
    except Exception:
        pass

    return fallback
