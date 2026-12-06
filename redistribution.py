"""Smart redistribution engine matching shortage facilities with safe donor surplus."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


DONOR_FORECAST_DAYS = 14
DONOR_SAFETY_DAYS = 7
RECIPIENT_TARGET_DAYS = 14


def compute_shareable_surplus(
    risk_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    forecast_curves: Dict[Tuple[str, str], pd.DataFrame],
    closed_facilities: Optional[Iterable[str]] = None,
    shared_overrides: Optional[Dict[str, bool]] = None,
) -> pd.DataFrame:
    """Calculate true shareable surplus per (facility, medicine) without risking donor safety.

    surplus = current_stock - forecast_need_14d - safety_buffer_7d
    Only batches with shared_for_network=True and days_to_expiry >= 5 are shareable.
    """
    closed_set = set(closed_facilities or [])
    overrides = shared_overrides or {}

    exp_copy = expiry_df.copy()
    if overrides:
        exp_copy["shared_for_network"] = exp_copy.apply(
            lambda r: overrides.get(r["batch_id"], r["shared_for_network"]), axis=1
        )

    rows = []
    for _, r in risk_df.iterrows():
        fid = r["facility_id"]
        mid = r["medicine_id"]
        if fid in closed_set:
            continue

        curve = forecast_curves.get((fid, mid))
        if curve is not None and not curve.empty:
            need_14d = float(curve["forecast_units"].iloc[:DONOR_FORECAST_DAYS].sum())
        else:
            need_14d = float(r["avg_daily_demand"]) * DONOR_FORECAST_DAYS

        safety_buffer = float(r["avg_daily_demand"]) * DONOR_SAFETY_DAYS
        protected_stock = need_14d + safety_buffer
        true_surplus = max(0, int(math.floor(float(r["current_stock"]) - protected_stock)))
        if true_surplus <= 0:
            continue

        eligible_batches = exp_copy[
            (exp_copy["facility_id"] == fid)
            & (exp_copy["medicine_id"] == mid)
            & (exp_copy["shared_for_network"] == True)  # noqa: E712
            & (exp_copy["days_to_expiry"] >= 5)
        ].sort_values("days_to_expiry")

        if eligible_batches.empty:
            continue

        eligible_qty = int(eligible_batches["quantity"].sum())
        shareable_qty = min(true_surplus, eligible_qty)
        if shareable_qty <= 0:
            continue

        earliest_batch = eligible_batches.iloc[0]
        total_wasted_risk = int(eligible_batches["predicted_wasted_units"].sum())

        rows.append(
            {
                "facility_id": fid,
                "facility_name": r["facility_name"],
                "facility_short": r["facility_short"],
                "facility_type": r["facility_type"],
                "medicine_id": mid,
                "medicine_name": r["medicine_name"],
                "unit": r["unit"],
                "criticality": r["criticality"],
                "unit_cost": float(r["unit_cost"]),
                "cold_chain": bool(r["cold_chain"]),
                "shareable_qty": int(shareable_qty),
                "earliest_batch_id": earliest_batch["batch_id"],
                "earliest_expiry_date": earliest_batch["expiry_date"],
                "earliest_days_to_expiry": int(earliest_batch["days_to_expiry"]),
                "donor_wasted_risk_units": total_wasted_risk,
                # Keep full stock internal; only shareable_qty is shown in Hub search
                "_internal_donor_stock": int(r["current_stock"]),
                "_internal_protected_stock": round(protected_stock, 1),
            }
        )

    return pd.DataFrame(rows)


def generate_transfer_proposals(
    risk_df: pd.DataFrame,
    surplus_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    distance_df: pd.DataFrame,
    forecast_curves: Dict[Tuple[str, str], pd.DataFrame],
    closed_facilities: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Rank and generate transfer proposals matching at-risk clinics to safe donors."""
    if risk_df.empty or surplus_df.empty:
        return pd.DataFrame()

    closed_set = set(closed_facilities or [])
    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")
    dist_lookup = {
        (row["from_facility_id"], row["to_facility_id"]): (
            float(row["distance_km"]),
            int(row["travel_time_min"]),
        )
        for _, row in distance_df.iterrows()
    }

    needy = risk_df[risk_df["risk_level"].isin(["Critical", "High", "Medium"])].copy()
    if needy.empty:
        return pd.DataFrame()

    proposals: List[Dict] = []

    for _, need in needy.iterrows():
        rec_id = need["facility_id"]
        mid = need["medicine_id"]
        if rec_id in closed_set:
            continue

        rec_fac = fac_lookup.get(rec_id, {})
        med = med_lookup.get(mid, {})
        needs_cold_chain = bool(med.get("cold_chain", False))
        if needs_cold_chain and not bool(rec_fac.get("cold_chain_capable", False)):
            continue

        curve = forecast_curves.get((rec_id, mid))
        if curve is not None and not curve.empty:
            target_need = float(curve["forecast_units"].iloc[:RECIPIENT_TARGET_DAYS].sum())
        else:
            target_need = float(need["avg_daily_demand"]) * RECIPIENT_TARGET_DAYS

        shortfall_qty = max(1, int(math.ceil(target_need - float(need["current_stock"]))))

        donors = surplus_df[
            (surplus_df["medicine_id"] == mid) & (surplus_df["facility_id"] != rec_id)
        ]
        if donors.empty:
            continue

        for _, don in donors.iterrows():
            don_id = don["facility_id"]
            if don_id in closed_set:
                continue
            don_fac = fac_lookup.get(don_id, {})
            if needs_cold_chain and not bool(don_fac.get("cold_chain_capable", False)):
                continue

            dist_km, eta_min = dist_lookup.get((don_id, rec_id), (15.0, 40))
            transfer_qty = min(shortfall_qty, int(don["shareable_qty"]))
            if transfer_qty <= 0:
                continue

            # 1. Expiry score (0-35): prioritize rescuing stock about to expire
            days_exp = int(don["earliest_days_to_expiry"])
            if int(don["donor_wasted_risk_units"]) > 0:
                expiry_score = 25.0 + max(0.0, (35 - min(days_exp, 35)) / 35.0) * 10.0
            else:
                expiry_score = max(4.0, (90 - min(days_exp, 90)) / 90.0 * 18.0)

            # 2. Distance & transport score (0-30)
            dist_score = 30.0 * max(0.0, 1.0 - dist_km / 30.0)

            # 3. Cold-chain compatibility score (0-15)
            cold_score = 15.0 if needs_cold_chain else 12.0

            # 4. Urgency & coverage score (0-20)
            coverage_ratio = min(1.0, transfer_qty / max(1, shortfall_qty))
            urgency_score = (float(need["urgency_score"]) / 100.0) * 14.0 + coverage_ratio * 6.0

            match_score = round(min(100.0, expiry_score + dist_score + cold_score + urgency_score), 1)

            unit_cost = float(need["unit_cost"])
            units_rescued = min(transfer_qty, int(don["donor_wasted_risk_units"]))
            wastage_saved = round(units_rescued * unit_cost, 2)
            # Emergency procurement surcharge (35%) avoided when averting Critical/High stockout
            stockout_avoided = need["risk_level"] in ("Critical", "High")
            stockout_saved = round(transfer_qty * unit_cost * (0.35 if stockout_avoided else 0.15), 2)
            total_benefit = round(wastage_saved + stockout_saved, 2)

            days_added = round(transfer_qty / max(float(need["avg_daily_demand"]), 0.2), 1)
            supplier_lead_days = int(med.get("supplier_lead_time_days", 5))
            time_saved_hours = max(1, supplier_lead_days * 24 - max(1, int(round(eta_min / 60.0))))

            proposals.append(
                {
                    "proposal_id": f"PRP-{mid.split('-')[1]}-{don_fac.get('code', don_id)}2{rec_fac.get('code', rec_id)}",
                    "medicine_id": mid,
                    "medicine_name": need["medicine_name"],
                    "unit": need["unit"],
                    "criticality": need["criticality"],
                    "cold_chain": needs_cold_chain,
                    "donor_id": don_id,
                    "donor_name": don["facility_name"],
                    "donor_short": don["facility_short"],
                    "recipient_id": rec_id,
                    "recipient_name": need["facility_name"],
                    "recipient_short": need["facility_short"],
                    "recipient_risk": need["risk_level"],
                    "recipient_days_left": float(need["days_of_stock_left"]),
                    "donor_batch_id": don["earliest_batch_id"],
                    "donor_batch_expiry": don["earliest_expiry_date"],
                    "donor_days_to_expiry": days_exp,
                    "donor_shareable_qty": int(don["shareable_qty"]),
                    "requested_shortfall_qty": shortfall_qty,
                    "transfer_qty": int(transfer_qty),
                    "distance_km": dist_km,
                    "eta_minutes": eta_min,
                    "route": f"{don['facility_short']} -> {need['facility_short']} ({dist_km:.1f} km)",
                    "match_score": match_score,
                    "units_saved_from_expiry": int(units_rescued),
                    "wastage_avoided_value": wastage_saved,
                    "stockout_avoided": stockout_avoided,
                    "stockout_avoided_value": stockout_saved,
                    "total_benefit_value": total_benefit,
                    "days_of_supply_added": days_added,
                    "time_saved_hours": time_saved_hours,
                    "cold_chain_verified": True,
                }
            )

    if not proposals:
        return pd.DataFrame()

    prop_df = pd.DataFrame(proposals)
    prop_df = prop_df.sort_values(
        ["match_score", "total_benefit_value"], ascending=[False, False]
    ).reset_index(drop=True)
    return prop_df


TRANSFER_STATUSES = ("Requested", "Counter-offered", "Approved", "In transit", "Received", "Rejected")


def create_transfer_request(
    requests_list: List[Dict],
    audit_log: List[Dict],
    *,
    donor_id: str,
    donor_short: str,
    recipient_id: str,
    recipient_short: str,
    medicine_id: str,
    medicine_name: str,
    unit: str,
    quantity: int,
    batch_id: str,
    distance_km: float,
    eta_minutes: int,
    unit_cost: float,
    units_saved_from_expiry: int,
    stockout_avoided: bool,
    requested_by_officer: str,
    timestamp: str,
) -> Dict:
    """Create a new stock transfer request and append an audit log entry."""
    if donor_id == recipient_id:
        raise ValueError("A facility cannot send a stock request to itself.")
    if quantity <= 0:
        raise ValueError("Requested quantity must be positive.")

    req_id = f"REQ-{len(requests_list) + 101}"
    wastage_val = round(min(quantity, units_saved_from_expiry) * unit_cost, 2)
    stockout_val = round(quantity * unit_cost * (0.35 if stockout_avoided else 0.15), 2)

    req = {
        "request_id": req_id,
        "created_at": timestamp,
        "donor_id": donor_id,
        "donor_short": donor_short,
        "recipient_id": recipient_id,
        "recipient_short": recipient_short,
        "medicine_id": medicine_id,
        "medicine_name": medicine_name,
        "unit": unit,
        "requested_qty": int(quantity),
        "approved_qty": int(quantity),
        "batch_id": batch_id,
        "distance_km": float(distance_km),
        "eta_minutes": int(eta_minutes),
        "unit_cost": float(unit_cost),
        "units_saved_from_expiry": int(min(quantity, units_saved_from_expiry)),
        "wastage_avoided_value": wastage_val,
        "stockout_avoided": bool(stockout_avoided),
        "stockout_avoided_value": stockout_val,
        "status": "Requested",
        "donor_decision": "Pending",
        "authorised_signoff": False,
        "authorised_officer": "",
        "requested_by": requested_by_officer,
        "note": "",
    }
    requests_list.insert(0, req)
    audit_log.insert(
        0,
        {
            "timestamp": timestamp,
            "request_id": req_id,
            "actor_facility": recipient_short,
            "authorised_officer": requested_by_officer,
            "action": "Requested Stock",
            "details": f"{recipient_short} requested {quantity} {unit} of {medicine_name} from {donor_short}.",
        },
    )
    return req


def process_donor_decision(
    requests_list: List[Dict],
    audit_log: List[Dict],
    *,
    request_id: str,
    decision: str,
    donor_officer: str,
    authorised_confirmed: bool,
    timestamp: str,
    counter_qty: Optional[int] = None,
    note: str = "",
) -> Tuple[bool, str]:
    """Process donor inbox decision (Approve / Counter-offer / Reject) with mandatory officer sign-off."""
    req = next((r for r in requests_list if r["request_id"] == request_id), None)
    if req is None:
        return False, "Request not found."

    if decision == "Reject":
        req["status"] = "Rejected"
        req["donor_decision"] = "Rejected"
        req["note"] = note or "Declined by donor facility."
        audit_log.insert(
            0,
            {
                "timestamp": timestamp,
                "request_id": request_id,
                "actor_facility": req["donor_short"],
                "authorised_officer": donor_officer,
                "action": "Rejected Transfer",
                "details": f"{req['donor_short']} declined {req['requested_qty']} {req['unit']} of {req['medicine_name']}. {req['note']}",
            },
        )
        return True, "Transfer request declined."

    if not authorised_confirmed:
        return False, "Authorised personnel sign-off is required before approving or counter-offering a transfer."

    if decision == "Counter-offer":
        new_qty = max(1, int(counter_qty or req["requested_qty"]))
        req["approved_qty"] = new_qty
        req["status"] = "Counter-offered"
        req["donor_decision"] = f"Counter-offered {new_qty} {req['unit']}"
        req["authorised_signoff"] = True
        req["authorised_officer"] = donor_officer
        req["note"] = note or f"Offered {new_qty} {req['unit']} safely."
        audit_log.insert(
            0,
            {
                "timestamp": timestamp,
                "request_id": request_id,
                "actor_facility": req["donor_short"],
                "authorised_officer": donor_officer,
                "action": "Counter-offered",
                "details": f"{req['donor_short']} offered {new_qty} {req['unit']} of {req['medicine_name']} (signed off by {donor_officer}).",
            },
        )
        return True, f"Counter-offer for {new_qty} {req['unit']} sent."

    if decision == "Approve":
        req["status"] = "Approved"
        req["donor_decision"] = "Approved"
        req["authorised_signoff"] = True
        req["authorised_officer"] = donor_officer
        req["note"] = note or "Approved for cold-chain/courier dispatch."
        audit_log.insert(
            0,
            {
                "timestamp": timestamp,
                "request_id": request_id,
                "actor_facility": req["donor_short"],
                "authorised_officer": donor_officer,
                "action": "Approved Transfer",
                "details": (
                    f"{donor_officer} authorised transfer of {req['approved_qty']} {req['unit']} "
                    f"of {req['medicine_name']} to {req['recipient_short']}."
                ),
            },
        )
        return True, "Transfer approved with authorised officer sign-off."

    return False, f"Unknown decision: {decision}"


def accept_counter_offer(
    requests_list: List[Dict],
    audit_log: List[Dict],
    *,
    request_id: str,
    recipient_officer: str,
    timestamp: str,
) -> Tuple[bool, str]:
    """Recipient accepts a donor counter-offer, moving status to Approved."""
    req = next((r for r in requests_list if r["request_id"] == request_id), None)
    if req is None or req["status"] != "Counter-offered":
        return False, "Counter-offer is not active."
    if not req.get("authorised_signoff"):
        return False, "Donor authorised sign-off missing."
    req["status"] = "Approved"
    req["units_saved_from_expiry"] = min(int(req["approved_qty"]), int(req["units_saved_from_expiry"]))
    req["wastage_avoided_value"] = round(req["units_saved_from_expiry"] * req["unit_cost"], 2)
    req["stockout_avoided_value"] = round(
        req["approved_qty"] * req["unit_cost"] * (0.35 if req["stockout_avoided"] else 0.15), 2
    )
    audit_log.insert(
        0,
        {
            "timestamp": timestamp,
            "request_id": request_id,
            "actor_facility": req["recipient_short"],
            "authorised_officer": recipient_officer,
            "action": "Accepted Counter-offer",
            "details": f"{req['recipient_short']} accepted {req['approved_qty']} {req['unit']} of {req['medicine_name']}.",
        },
    )
    return True, "Counter-offer accepted and ready for dispatch."


def advance_transfer_status(
    requests_list: List[Dict],
    audit_log: List[Dict],
    batches_df: pd.DataFrame,
    *,
    request_id: str,
    next_status: str,
    officer_name: str,
    timestamp: str,
) -> Tuple[pd.DataFrame, bool, str]:
    """Advance an Approved request to 'In transit' or 'Received', updating batch stock on receipt."""
    req = next((r for r in requests_list if r["request_id"] == request_id), None)
    if req is None:
        return batches_df, False, "Request not found."

    if next_status == "In transit":
        if req["status"] != "Approved" or not req.get("authorised_signoff"):
            return batches_df, False, "Transfer must be Approved with authorised sign-off before dispatch."
        req["status"] = "In transit"
        audit_log.insert(
            0,
            {
                "timestamp": timestamp,
                "request_id": request_id,
                "actor_facility": req["donor_short"],
                "authorised_officer": officer_name,
                "action": "Dispatched (In transit)",
                "details": f"Courier dispatched {req['approved_qty']} {req['unit']} from {req['donor_short']} to {req['recipient_short']} (ETA {req['eta_minutes']} mins).",
            },
        )
        return batches_df, True, "Transfer marked In transit."

    if next_status == "Received":
        if req["status"] not in ("Approved", "In transit") or not req.get("authorised_signoff"):
            return batches_df, False, "Transfer must be Approved/In transit before receipt."

        qty_to_move = int(req["approved_qty"])
        updated = batches_df.copy()

        # Deduct from donor batches FEFO
        donor_mask = (
            (updated["facility_id"] == req["donor_id"])
            & (updated["medicine_id"] == req["medicine_id"])
            & (updated["quantity"] > 0)
        )
        donor_indices = updated[donor_mask].sort_values("expiry_date").index.tolist()

        remaining_move = qty_to_move
        moved_expiry = None
        for idx in donor_indices:
            if remaining_move <= 0:
                break
            avail = int(updated.loc[idx, "quantity"])
            take = min(avail, remaining_move)
            updated.loc[idx, "quantity"] = avail - take
            if moved_expiry is None:
                moved_expiry = updated.loc[idx, "expiry_date"]
            remaining_move -= take

        actually_moved = qty_to_move - remaining_move
        if actually_moved > 0:
            new_batch = pd.DataFrame(
                [
                    {
                        "batch_id": f"TR-{request_id.split('-')[1]}",
                        "facility_id": req["recipient_id"],
                        "medicine_id": req["medicine_id"],
                        "quantity": actually_moved,
                        "expiry_date": moved_expiry or "2026-12-30",
                        "unit_cost": req["unit_cost"],
                        "shared_for_network": False,
                    }
                ]
            )
            updated = pd.concat([updated, new_batch], ignore_index=True)
            updated = updated[updated["quantity"] > 0].reset_index(drop=True)

        req["status"] = "Received"
        audit_log.insert(
            0,
            {
                "timestamp": timestamp,
                "request_id": request_id,
                "actor_facility": req["recipient_short"],
                "authorised_officer": officer_name,
                "action": "Confirmed Receipt",
                "details": f"{req['recipient_short']} received {actually_moved} {req['unit']} of {req['medicine_name']} from {req['donor_short']}.",
            },
        )
        return updated, True, f"Received {actually_moved} {req['unit']} into {req['recipient_short']} inventory."

    return batches_df, False, f"Unsupported status transition: {next_status}"

