"""MedLink — Medicine Supply Intelligence Network (Streamlit App)."""

from __future__ import annotations

from datetime import datetime
import html
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_gen import get_reference_date, load_data
from expiry import analyze_batch_expiry
from forecasting import compute_stockout_risks
from insights import explain_risk_decision
from procurement import compute_procurement_plan
from redistribution import (
    accept_counter_offer,
    advance_transfer_status,
    compute_shareable_surplus,
    create_transfer_request,
    generate_transfer_proposals,
    process_donor_decision,
)
from styles import (
    FAVICON_SVG,
    PALETTE,
    RISK_COLORS,
    apply_plotly_theme,
    inject_custom_css,
    pill_html,
    render_chart_lead,
    render_empty_state,
    render_html,
    render_topbar,
)

st.set_page_config(
    page_title="MedLink — No clinic left empty-handed",
    page_icon=FAVICON_SVG,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

MAIN_PAGES = [
    "My Clinic",
    "Overview",
    "Connected Network Hub",
    "Forecasts & Expiring Stock",
    "Smart Advice & Ordering",
    "Impact Dashboard",
]

HUB_TABS = [
    "Find Medicine Nearby",
    "Requests I Sent",
    "Requests I Received",
]


def _init_session_state(base_data: Dict[str, pd.DataFrame], ref_date) -> None:
    """Initialize mutable network hub state once per session."""
    if "batches_df" not in st.session_state:
        st.session_state["batches_df"] = base_data["inventory_batches"].copy()

    if "shared_overrides" not in st.session_state:
        st.session_state["shared_overrides"] = {}

    if "requests_list" not in st.session_state:
        # Seed one completed transfer so the Impact Dashboard and Activity Log start with real history
        st.session_state["requests_list"] = [
            {
                "request_id": "REQ-100",
                "created_at": f"{ref_date.isoformat()} 09:15",
                "donor_id": "FAC-D",
                "donor_short": "Deccan Medical",
                "recipient_id": "FAC-E",
                "recipient_short": "Ekta Clinic",
                "medicine_id": "MED-11",
                "medicine_name": "Azithromycin 500mg",
                "unit": "packs",
                "requested_qty": 12,
                "approved_qty": 12,
                "batch_id": "B-D-11-01",
                "distance_km": 12.4,
                "eta_minutes": 33,
                "unit_cost": 130.0,
                "units_saved_from_expiry": 9,
                "wastage_avoided_value": 1170.0,
                "stockout_avoided": True,
                "stockout_avoided_value": 546.0,
                "status": "Received",
                "donor_decision": "Approved",
                "authorised_signoff": True,
                "authorised_officer": "Dr. Suresh Kulkarni",
                "requested_by": "Nurse Priya Nair",
                "note": "Delivered in morning courier run.",
            }
        ]

    if "audit_log" not in st.session_state:
        st.session_state["audit_log"] = [
            {
                "timestamp": f"{ref_date.isoformat()} 09:48",
                "request_id": "REQ-100",
                "actor_facility": "Ekta Clinic",
                "authorised_officer": "Nurse Priya Nair",
                "action": "Marked as Received",
                "details": "Ekta Clinic received 12 packs of Azithromycin 500mg from Deccan Medical (9 packs saved from expiring).",
            },
            {
                "timestamp": f"{ref_date.isoformat()} 09:20",
                "request_id": "REQ-100",
                "actor_facility": "Deccan Medical",
                "authorised_officer": "Dr. Suresh Kulkarni",
                "action": "Approved Transfer",
                "details": "Dr. Suresh Kulkarni signed off on sending 12 packs of Azithromycin 500mg to Ekta Clinic.",
            },
        ]

    defaults = {
        "signed_in_facility": "FAC-A",
        "active_page": "My Clinic",
        "hub_subtab": "Find Medicine Nearby",
        "hub_search_med": "MED-X",
        "story_open": False,
        "story_step": 0,
        "demand_spike_pct": 0,
        "supplier_delay_days": 0,
        "closed_facilities": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Apply any deferred programmatic navigation safely before widgets render
    if "nav_target_page" in st.session_state:
        st.session_state["active_page"] = st.session_state.pop("nav_target_page")
    if "nav_target_hub_tab" in st.session_state:
        st.session_state["hub_subtab"] = st.session_state.pop("nav_target_hub_tab")
    if "nav_target_med" in st.session_state:
        st.session_state["hub_search_med"] = st.session_state.pop("nav_target_med")
    if "nav_target_facility" in st.session_state:
        st.session_state["signed_in_facility"] = st.session_state.pop("nav_target_facility")


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _reset_demo(base_data: Dict[str, pd.DataFrame], ref_date) -> None:
    for key in ("batches_df", "shared_overrides", "requests_list", "audit_log"):
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["demand_spike_pct"] = 0
    st.session_state["supplier_delay_days"] = 0
    st.session_state["closed_facilities"] = []
    st.session_state["story_step"] = 0
    _init_session_state(base_data, ref_date)


def _send_request_from_ui(
    *,
    signed_in_id: str,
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
):
    """Safely send a request, blocking any attempt for a facility to request from itself."""
    if signed_in_id != recipient_id:
        return False, f"Please sign in as {recipient_short} first to send this request."
    if donor_id == recipient_id or donor_id == signed_in_id:
        return False, "A clinic cannot send a stock request to itself. Please choose another clinic."

    req = create_transfer_request(
        st.session_state["requests_list"],
        st.session_state["audit_log"],
        donor_id=donor_id,
        donor_short=donor_short,
        recipient_id=recipient_id,
        recipient_short=recipient_short,
        medicine_id=medicine_id,
        medicine_name=medicine_name,
        unit=unit,
        quantity=quantity,
        batch_id=batch_id,
        distance_km=distance_km,
        eta_minutes=eta_minutes,
        unit_cost=unit_cost,
        units_saved_from_expiry=units_saved_from_expiry,
        stockout_avoided=stockout_avoided,
        requested_by_officer=requested_by_officer,
        timestamp=_now_str(),
    )
    return True, f"Request {req['request_id']} sent to {donor_short}'s inbox (Requests I Received)."


def _render_story_walkthrough(
    risk_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    fac_lookup: Dict,
    signed_in_id: str,
) -> None:
    """Interactive 4-step walkthrough of the Facility A / Medicine X story."""
    ax_rows = risk_df[(risk_df["facility_id"] == "FAC-A") & (risk_df["medicine_id"] == "MED-X")]
    bx_rows = expiry_df[expiry_df["batch_id"] == "B-B-X-01"]
    prop_ax = proposals_df[
        (proposals_df["recipient_id"] == "FAC-A")
        & (proposals_df["medicine_id"] == "MED-X")
        & (proposals_df["donor_id"] == "FAC-B")
    ]

    ax_days = float(ax_rows.iloc[0]["days_of_stock_left"]) if not ax_rows.empty else 4.0
    ax_stock = int(ax_rows.iloc[0]["current_stock"]) if not ax_rows.empty else 5
    bx_waste = int(bx_rows.iloc[0]["predicted_wasted_units"]) if not bx_rows.empty else 20
    bx_exp_days = int(bx_rows.iloc[0]["days_to_expiry"]) if not bx_rows.empty else 14

    if not prop_ax.empty:
        p0 = prop_ax.iloc[0]
        t_qty = int(p0["transfer_qty"])
        eta = int(p0["eta_minutes"])
        dist = float(p0["distance_km"])
        saved_val = float(p0["total_benefit_value"])
        waste_saved = int(p0["units_saved_from_expiry"])
    else:
        t_qty, eta, dist, saved_val, waste_saved = 13, 16, 5.1, 7371.0, 13

    steps = [
        {
            "badge": "Step 1 of 4 — The Hidden Shortage",
            "title": "Asha Nagar PHC (Facility A) has only 5 vials of Medicine X left",
            "body": (
                f"Patients at Asha Nagar PHC use about 1.25 vials of Insulin Glargine (Medicine X) per day. "
                f"With only {ax_stock} vials on the shelf and a supplier delivery 9 days away, "
                f"they will run out in {ax_days:.1f} days."
            ),
        },
        {
            "badge": "Step 2 of 4 — The Unused Surplus Nearby",
            "title": "Just 5 km away, Bharati Hospital (Facility B) holds 100 vials — and some will expire",
            "body": (
                f"Bharati General Hospital holds 100 vials of Medicine X. "
                f"Their oldest batch (45 vials) expires in {bx_exp_days} days, so about {bx_waste} vials "
                f"will expire unused unless shared with another clinic."
            ),
        },
        {
            "badge": "Step 3 of 4 — A Safe Match",
            "title": f"MedLink suggests sending {t_qty} vials in {eta} minutes while keeping Facility B safe",
            "body": (
                f"After protecting 3 weeks of Bharati Hospital's own patient buffer, MedLink finds "
                f"they can safely spare {t_qty} vials from the batch expiring soonest. "
                f"The {dist:.1f} km trip takes {eta} minutes instead of waiting days for a supplier."
            ),
        },
        {
            "badge": "Step 4 of 4 — Problem Solved",
            "title": f"One approved transfer prevents a shortage and saves ₹{saved_val:,.0f}",
            "body": (
                f"When Dr. Arjun Menon approves the request at Bharati Hospital, Asha Nagar gains 10+ days of stock, "
                f"{waste_saved} vials are saved from going to waste, and neither clinic runs short."
            ),
        },
    ]

    idx = int(st.session_state.get("story_step", 0)) % len(steps)
    cur = steps[idx]

    render_html(
        f"""
        <div class="med-sky-panel">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            {pill_html(cur["badge"], "sky")}
            <span class="med-muted">Demo Story: Asha Nagar PHC &amp; Medicine X</span>
          </div>
          <h3 style="margin-top:0.55rem;margin-bottom:0.35rem;">{html.escape(cur["title"])}</h3>
          <p style="margin-bottom:0;">{html.escape(cur["body"])}</p>
        </div>
        """
    )

    c1, c2, c3, c4 = st.columns([1, 1, 2.2, 1])
    with c1:
        if st.button("Previous step", disabled=(idx == 0), key="story_prev"):
            st.session_state["story_step"] = idx - 1
            st.rerun()
    with c2:
        if st.button("Next step", disabled=(idx == len(steps) - 1), type="primary", key="story_next"):
            st.session_state["story_step"] = idx + 1
            st.rerun()
    with c3:
        if signed_in_id == "FAC-A" and not prop_ax.empty:
            if st.button("Request Medicine X from Bharati Hospital", key="story_exec"):
                p0 = prop_ax.iloc[0]
                ok, msg = _send_request_from_ui(
                    signed_in_id=signed_in_id,
                    donor_id=p0["donor_id"],
                    donor_short=p0["donor_short"],
                    recipient_id="FAC-A",
                    recipient_short=p0["recipient_short"],
                    medicine_id=p0["medicine_id"],
                    medicine_name=p0["medicine_name"],
                    unit=p0["unit"],
                    quantity=int(p0["transfer_qty"]),
                    batch_id=p0["donor_batch_id"],
                    distance_km=float(p0["distance_km"]),
                    eta_minutes=int(p0["eta_minutes"]),
                    unit_cost=float(
                        risk_df[(risk_df["facility_id"] == "FAC-A") & (risk_df["medicine_id"] == "MED-X")].iloc[0]["unit_cost"]
                    ),
                    units_saved_from_expiry=int(p0["units_saved_from_expiry"]),
                    stockout_avoided=True,
                    requested_by_officer=fac_lookup["FAC-A"]["authorised_officer"],
                )
                (st.success if ok else st.error)(msg)
        elif signed_in_id != "FAC-A":
            if st.button("Sign in as Asha Nagar PHC to try this request", key="story_switch_a"):
                st.session_state["nav_target_facility"] = "FAC-A"
                st.rerun()
    with c4:
        if st.button("Close story", key="story_close"):
            st.session_state["story_open"] = False
            st.rerun()


def _build_network_map(
    facilities_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    closed_facilities: List[str],
    signed_in_id: str,
) -> go.Figure:
    """Build a crisp, offline-reliable Plotly spatial risk map with recommended routes."""
    worst_order = {"Critical": 0, "High": 1, "Medium": 2, "Safe": 3}
    fig = go.Figure()

    fac_coords = facilities_df.set_index("facility_id").to_dict("index")

    if not proposals_df.empty:
        seen_routes = set()
        for _, prop in proposals_df.head(6).iterrows():
            pair = (prop["donor_id"], prop["recipient_id"])
            if pair in seen_routes:
                continue
            seen_routes.add(pair)
            d = fac_coords.get(prop["donor_id"])
            r = fac_coords.get(prop["recipient_id"])
            if not d or not r:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[d["longitude"], r["longitude"]],
                    y=[d["latitude"], r["latitude"]],
                    mode="lines",
                    line=dict(color="#0F5C5C", width=2.2, dash="dot"),
                    hoverinfo="text",
                    text=(
                        f"Suggested transfer: {prop['donor_short']} -> {prop['recipient_short']}<br>"
                        f"{prop['transfer_qty']} {prop['unit']} of {prop['medicine_name']} ({prop['eta_minutes']} mins)"
                    ),
                    showlegend=False,
                )
            )

    fac_records = []
    for _, fac in facilities_df.iterrows():
        fid = fac["facility_id"]
        if fid in closed_facilities:
            status = "Closed"
            alerts = 0
            top_issue = "Temporarily closed (What-If)"
        else:
            sub = risk_df[risk_df["facility_id"] == fid] if not risk_df.empty else pd.DataFrame()
            if sub.empty:
                status = "Safe"
                alerts = 0
                top_issue = "All medicines adequately stocked"
            else:
                sub = sub.assign(_ord=sub["risk_level"].map(worst_order)).sort_values(
                    ["_ord", "days_of_stock_left"]
                )
                status = sub.iloc[0]["risk_level"]
                alerts = int(sub["risk_level"].isin(["Critical", "High"]).sum())
                top_row = sub.iloc[0]
                top_issue = (
                    f"{top_row['medicine_name']}: {top_row['days_of_stock_left']:.1f}d left"
                    if status != "Safe"
                    else "All medicines adequately stocked"
                )
        fac_records.append(
            {
                **fac.to_dict(),
                "status": status,
                "alerts": alerts,
                "top_issue": top_issue,
                "is_signed": fid == signed_in_id,
            }
        )

    map_df = pd.DataFrame(fac_records)
    color_map = {**RISK_COLORS, "Closed": "#94A3B8"}

    for status_label in ["Critical", "High", "Medium", "Safe", "Closed"]:
        sub = map_df[map_df["status"] == status_label]
        if sub.empty:
            continue
        sizes = [24 if s else 17 for s in sub["is_signed"]]
        line_widths = [3.2 if s else 1.8 for s in sub["is_signed"]]
        fig.add_trace(
            go.Scatter(
                x=sub["longitude"],
                y=sub["latitude"],
                mode="markers+text",
                name=status_label,
                text=sub["short_name"],
                textposition="top center",
                textfont=dict(size=11.5, color="#1C2B2D", family="DM Sans, sans-serif"),
                marker=dict(
                    size=sizes,
                    color=color_map[status_label],
                    line=dict(color="#FFFFFF", width=line_widths),
                    opacity=0.95,
                ),
                customdata=sub[["facility_type", "zone", "alerts", "top_issue", "cold_chain_capable"]],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Zone: %{customdata[1]}<br>"
                    "Low-stock alerts: %{customdata[2]}<br>"
                    "Top watch: %{customdata[3]}<br>"
                    "Cold-chain fridge: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    apply_plotly_theme(fig, height=380)
    fig.update_xaxes(title_text="East–West Position", showticklabels=False)
    fig.update_yaxes(title_text="North–South Position", showticklabels=False)
    fig.update_layout(margin=dict(l=16, r=16, t=32, b=16))
    return fig


def _render_status_tracker(status: str) -> str:
    """Render a compact step-by-step status tracker with coloured pills."""
    if status == "Rejected":
        return pill_html("Rejected", "Critical")
    stages = ["Requested", "Approved", "In transit", "Received"]
    active_idx = stages.index(status) if status in stages else 0
    parts = []
    for i, stg in enumerate(stages):
        if i < active_idx:
            parts.append(f'<span class="med-pill pill-safe">&#10003; {stg}</span>')
        elif i == active_idx:
            kind = "high" if status in ("Requested", "Counter-offered") else ("sky" if status == "In transit" else "safe")
            parts.append(f'<span class="med-pill pill-{kind}">{stg}</span>')
        else:
            parts.append(f'<span class="med-pill" style="background:#EFEAE2;color:#7A8A8C;">{stg}</span>')
    if status == "Counter-offered":
        parts.insert(1, pill_html("Counter-offered", "High"))
    return " &rarr; ".join(parts)


def main() -> None:
    base_data = load_data()
    ref_date = get_reference_date(base_data["consumption"])
    _init_session_state(base_data, ref_date)

    facilities_df = base_data["facilities"]
    medicines_df = base_data["medicines"]
    consumption_df = base_data["consumption"]
    distance_df = base_data["distance_matrix"]
    incoming_df = base_data["incoming_orders"]
    batches_df = st.session_state["batches_df"]

    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")
    fac_options = facilities_df["facility_id"].tolist()

    # ------------------------------------------------------------------
    # TOP FACILITY SELECTOR ("You are signed in as:") + BRANDED TOP BAR
    # ------------------------------------------------------------------
    top_sel_col, top_info_col = st.columns([1.8, 1.4], vertical_alignment="bottom")
    with top_sel_col:
        signed_in_id = st.selectbox(
            "You are signed in as:",
            options=fac_options,
            format_func=lambda fid: fac_lookup[fid]["name"],
            key="signed_in_facility",
        )
    signed_fac = fac_lookup[signed_in_id]

    # Sidebar: Demo Story + What-If Scenarios
    with st.sidebar:
        st.markdown("### Guided Walkthrough")
        st.caption("New here? See how MedLink solves a real shortage step by step.")
        if st.button("Show me the story", type="primary", use_container_width=True):
            st.session_state["story_open"] = True
            st.session_state["story_step"] = 0
            st.rerun()

        st.divider()
        st.markdown("### Test Scenarios (What-If)")
        st.caption("Adjust these sliders to see how the network handles unexpected changes.")
        demand_spike_pct = st.slider(
            "Patient demand change (%)",
            min_value=-20,
            max_value=100,
            step=5,
            key="demand_spike_pct",
        )
        supplier_delay_days = st.slider(
            "Supplier delivery delay (days)",
            min_value=0,
            max_value=14,
            step=1,
            key="supplier_delay_days",
        )
        closed_facilities = st.multiselect(
            "Temporarily closed clinics",
            options=fac_options,
            format_func=lambda fid: fac_lookup[fid]["short_name"],
            key="closed_facilities",
        )

        st.divider()
        if st.button("Reset demo data & sliders", use_container_width=True):
            _reset_demo(base_data, ref_date)
            st.rerun()

    # Core calculations
    risk_df, forecast_curves = compute_stockout_risks(
        facilities_df,
        medicines_df,
        consumption_df,
        batches_df,
        reference_date=ref_date,
        demand_spike_pct=float(demand_spike_pct),
        closed_facilities=closed_facilities,
    )
    expiry_df = analyze_batch_expiry(
        batches_df,
        facilities_df,
        medicines_df,
        forecast_curves,
        reference_date=ref_date,
        closed_facilities=closed_facilities,
    )
    surplus_df = compute_shareable_surplus(
        risk_df,
        expiry_df,
        forecast_curves,
        closed_facilities=closed_facilities,
        shared_overrides=st.session_state["shared_overrides"],
    )
    proposals_df = generate_transfer_proposals(
        risk_df,
        surplus_df,
        facilities_df,
        medicines_df,
        distance_df,
        forecast_curves,
        closed_facilities=closed_facilities,
    )
    procurement_df = compute_procurement_plan(
        risk_df,
        medicines_df,
        incoming_df,
        proposals_df,
        forecast_curves,
        reference_date=ref_date,
        supplier_delay_days=int(supplier_delay_days),
        closed_facilities=closed_facilities,
    )

    urgent_week_df = (
        risk_df[(risk_df["days_of_stock_left"] <= 7.0) & (risk_df["risk_level"].isin(["Critical", "High"]))]
        if not risk_df.empty
        else pd.DataFrame()
    )
    preventable_count = (
        int(
            urgent_week_df.merge(
                proposals_df[["recipient_id", "medicine_id"]].drop_duplicates(),
                left_on=["facility_id", "medicine_id"],
                right_on=["recipient_id", "medicine_id"],
                how="inner",
            ).shape[0]
        )
        if (not urgent_week_df.empty and not proposals_df.empty)
        else 0
    )

    inbox_count = sum(
        1
        for r in st.session_state["requests_list"]
        if r["donor_id"] == signed_in_id and r["status"] == "Requested"
    )
    with top_info_col:
        inbox_badge = (
            pill_html(f"{inbox_count} incoming request(s) to review", "High")
            if inbox_count > 0
            else pill_html("Inbox clear", "Safe")
        )
        render_html(
            f"""
            <div style="display:flex;justify-content:flex-end;align-items:center;gap:0.6rem;flex-wrap:wrap;padding-bottom:0.45rem;">
              <span class="med-pill pill-sky">Officer: {html.escape(signed_fac['authorised_officer'])}</span>
              {inbox_badge}
            </div>
            """
        )

    render_topbar(
        signed_fac["short_name"],
        signed_fac["facility_type"],
        urgent_alerts=len(urgent_week_df),
    )

    if st.session_state.get("story_open"):
        _render_story_walkthrough(risk_df, expiry_df, proposals_df, fac_lookup, signed_in_id)

    # Top navigation (pill-styled radio so buttons can jump smoothly across pages)
    active_page = st.radio(
        "Navigate",
        options=MAIN_PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="active_page",
    )

    # ==================================================================
    # PAGE 1: MY CLINIC (ONLY the signed-in facility)
    # ==================================================================
    if active_page == "My Clinic":
        st.markdown(f"## {signed_fac['name']}")
        st.caption(
            f"Showing stock, low-supply warnings, and upcoming expiry dates only for {signed_fac['short_name']}."
        )

        if signed_in_id in closed_facilities:
            render_empty_state(
                f"{signed_fac['short_name']} is marked temporarily closed",
                "Remove this clinic from 'Temporarily closed clinics' in the sidebar to inspect its shelf stock.",
            )
        else:
            my_risk = (
                risk_df[risk_df["facility_id"] == signed_in_id].copy()
                if not risk_df.empty
                else pd.DataFrame()
            )
            my_exp = (
                expiry_df[expiry_df["facility_id"] == signed_in_id].copy()
                if not expiry_df.empty
                else pd.DataFrame()
            )
            my_surplus = (
                surplus_df[surplus_df["facility_id"] == signed_in_id].copy()
                if not surplus_df.empty
                else pd.DataFrame()
            )

            # Nearest expiry date & days per medicine at this clinic
            if not my_exp.empty:
                nearest_exp = (
                    my_exp.sort_values("days_to_expiry")
                    .groupby("medicine_id", as_index=False)
                    .first()[["medicine_id", "expiry_date", "days_to_expiry", "predicted_wasted_units"]]
                )
                med_table_df = my_risk.merge(nearest_exp, on="medicine_id", how="left")
            else:
                med_table_df = my_risk.copy()
                med_table_df["expiry_date"] = "-"
                med_table_df["days_to_expiry"] = 999
                med_table_df["predicted_wasted_units"] = 0

            med_table_df["days_to_expiry"] = med_table_df["days_to_expiry"].fillna(999).astype(int)
            med_table_df["predicted_wasted_units"] = med_table_df["predicted_wasted_units"].fillna(0).astype(int)

            def _clinic_status_pill(row) -> str:
                if row["risk_level"] == "Critical" or float(row["days_of_stock_left"]) <= 3.5:
                    return "Critical"
                if float(row["days_of_stock_left"]) < 7.0 or row["risk_level"] == "High":
                    return "Low"
                if int(row["days_to_expiry"]) < 30 or int(row["predicted_wasted_units"]) > 0:
                    return "Expiring"
                return "Safe"

            if not med_table_df.empty:
                med_table_df["clinic_status"] = med_table_df.apply(_clinic_status_pill, axis=1)
            else:
                med_table_df["clinic_status"] = []

            # Action needed box at top in plain English
            low_rows = med_table_df[med_table_df["days_of_stock_left"] < 7.0].sort_values("days_of_stock_left")
            if not low_rows.empty:
                top_low = low_rows.iloc[0]
                helpful_donors = (
                    surplus_df[
                        (surplus_df["medicine_id"] == top_low["medicine_id"])
                        & (surplus_df["facility_id"] != signed_in_id)
                    ]
                    if not surplus_df.empty
                    else pd.DataFrame()
                )
                donor_count = len(helpful_donors)
                if donor_count > 0:
                    help_phrase = f"{donor_count} nearby {'clinic' if donor_count == 1 else 'clinics'} can help."
                else:
                    help_phrase = "No nearby clinic has extra stock right now — consider placing an urgent supplier order."

                act_col, act_btn_col = st.columns([3.2, 1.1], vertical_alignment="center")
                with act_col:
                    render_html(
                        f"""
                        <div class="med-card risk-Critical">
                          <div style="margin-bottom:0.3rem;">{pill_html("Action needed", "Critical")}</div>
                          <h3 style="margin:0.1rem 0 0.25rem 0;">
                            {html.escape(top_low['medicine_name'])} will run out in {top_low['days_of_stock_left']:.1f} days. {help_phrase}
                          </h3>
                          <div class="med-muted">
                            You currently have {int(top_low['current_stock'])} {html.escape(top_low['unit'])} left
                            (about {top_low['avg_daily_demand']:.1f} used per day).
                          </div>
                        </div>
                        """
                    )
                with act_btn_col:
                    if st.button("Find it nearby", type="primary", use_container_width=True, key="my_clinic_find_btn"):
                        st.session_state["nav_target_page"] = "Connected Network Hub"
                        st.session_state["nav_target_hub_tab"] = "Find Medicine Nearby"
                        st.session_state["nav_target_med"] = top_low["medicine_id"]
                        st.rerun()
            else:
                exp_soon_count = int((med_table_df["days_to_expiry"] < 30).sum()) if not med_table_df.empty else 0
                extra_msg = (
                    f"{exp_soon_count} medicine(s) have batches expiring in under 30 days — consider sharing extra stock below."
                    if exp_soon_count > 0
                    else "Every medicine at your clinic has more than 7 days of stock on hand."
                )
                render_html(
                    f"""
                    <div class="med-card risk-Safe">
                      <div style="margin-bottom:0.3rem;">{pill_html("All stock healthy", "Safe")}</div>
                      <h3 style="margin:0.1rem 0 0.2rem 0;">No urgent shortages at {html.escape(signed_fac['short_name'])}</h3>
                      <div class="med-muted">{html.escape(extra_msg)}</div>
                    </div>
                    """
                )

            # Four summary cards
            total_meds = len(med_table_df)
            running_low_cnt = int((med_table_df["days_of_stock_left"] < 7.0).sum()) if total_meds else 0
            expiring_soon_cnt = int((med_table_df["days_to_expiry"] < 30).sum()) if total_meds else 0
            safe_cnt = int((med_table_df["clinic_status"] == "Safe").sum()) if total_meds else 0

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_html(
                    f"""
                    <div class="med-kpi-card">
                      <div class="med-kpi-label">Total Medicines</div>
                      <div class="med-kpi-value">{total_meds}</div>
                      <div class="med-kpi-sub">stocked at {html.escape(signed_fac['short_name'])}</div>
                    </div>
                    """
                )
            with c2:
                render_html(
                    f"""
                    <div class="med-kpi-card" style="border-left:4px solid #FF6B57;">
                      <div class="med-kpi-label">Running Low (&lt; 7 days)</div>
                      <div class="med-kpi-value">{running_low_cnt}</div>
                      <div class="med-kpi-sub">need refill soon</div>
                    </div>
                    """
                )
            with c3:
                render_html(
                    f"""
                    <div class="med-kpi-card" style="border-left:4px solid #F6B93B;">
                      <div class="med-kpi-label">Expiring Soon (&lt; 30 days)</div>
                      <div class="med-kpi-value">{expiring_soon_cnt}</div>
                      <div class="med-kpi-sub">use first or share</div>
                    </div>
                    """
                )
            with c4:
                render_html(
                    f"""
                    <div class="med-kpi-card" style="border-left:4px solid #3DAA7D;">
                      <div class="med-kpi-label">Safe</div>
                      <div class="med-kpi-value">{safe_cnt}</div>
                      <div class="med-kpi-sub">comfortably stocked</div>
                    </div>
                    """
                )

            # Clear table of every medicine at this clinic
            st.markdown("### All medicines on your shelf")
            status_choice = st.selectbox(
                "Filter by status",
                options=["All", "Critical", "Low", "Expiring", "Safe"],
                index=0,
                key="my_clinic_status_filter",
            )
            view_df = med_table_df.copy()
            if status_choice != "All":
                view_df = view_df[view_df["clinic_status"] == status_choice]

            status_rank = {"Critical": 0, "Low": 1, "Expiring": 2, "Safe": 3}
            if not view_df.empty:
                view_df = view_df.assign(_sr=view_df["clinic_status"].map(status_rank)).sort_values(
                    ["_sr", "days_of_stock_left"]
                )
                rows_html = []
                for _, r in view_df.iterrows():
                    days_str = f"{r['days_of_stock_left']:.1f} days" if r["days_of_stock_left"] < 900 else "90+ days"
                    so_date = r["predicted_stockout_date"] if r["predicted_stockout_date"] else "30+ days away"
                    exp_date = f"{r['expiry_date']} ({int(r['days_to_expiry'])}d)" if r["expiry_date"] != "-" else "-"
                    rows_html.append(
                        "<tr>"
                        f"<td><b>{html.escape(r['medicine_name'])}</b></td>"
                        f"<td>{int(r['current_stock'])} {html.escape(r['unit'])}</td>"
                        f"<td>{html.escape(days_str)}</td>"
                        f"<td>{html.escape(str(so_date))}</td>"
                        f"<td>{html.escape(exp_date)}</td>"
                        f"<td>{pill_html(r['clinic_status'], r['clinic_status'])}</td>"
                        "</tr>"
                    )
                render_html(
                    f"""
                    <div class="med-table-wrap">
                      <table class="med-table">
                        <thead>
                          <tr>
                            <th>Medicine</th>
                            <th>Current Stock</th>
                            <th>Days Left</th>
                            <th>Predicted Stockout Date</th>
                            <th>Nearest Expiry Date</th>
                            <th>Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {''.join(rows_html)}
                        </tbody>
                      </table>
                    </div>
                    """
                )
            else:
                render_empty_state(
                    f"No medicines match '{status_choice}'",
                    "Pick 'All' above to view every medicine stocked at your clinic.",
                )

            # Stock I can share
            st.markdown("### Stock I can share")
            st.caption("Extra stock above your own 3-week patient safety buffer that you can safely send to nearby clinics.")
            if my_surplus.empty:
                render_empty_state(
                    "No extra stock available to share right now",
                    "Your current stock is reserved to keep your own patients safely supplied for the next 3 weeks.",
                )
            else:
                sh_cols = st.columns(2)
                for i, (_, srow) in enumerate(my_surplus.sort_values("earliest_days_to_expiry").iterrows()):
                    waste_msg = (
                        f" • {int(srow['donor_wasted_risk_units'])} {srow['unit']} could expire unused if kept here"
                        if int(srow["donor_wasted_risk_units"]) > 0
                        else ""
                    )
                    with sh_cols[i % 2]:
                        render_html(
                            f"""
                            <div class="med-card risk-Safe">
                              <div style="display:flex;justify-content:space-between;align-items:center;">
                                <b>{html.escape(srow['medicine_name'])}</b>
                                {pill_html(f"Can share {int(srow['shareable_qty'])} {srow['unit']}", "Safe")}
                              </div>
                              <div class="med-muted" style="font-size:0.88rem;margin-top:0.25rem;">
                                Earliest expiry: {html.escape(str(srow['earliest_expiry_date']))} ({int(srow['earliest_days_to_expiry'])} days left){html.escape(waste_msg)}
                              </div>
                            </div>
                            """
                        )

    # ==================================================================
    # PAGE 2: OVERVIEW (10-second clarity + 3-step How to use this guide)
    # ==================================================================
    elif active_page == "Overview":
        # 3-step "How to use this" guide at the top of Overview
        render_html(
            """
            <div class="med-sky-panel">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
                <h3 style="margin:0;">How to use this</h3>
                <span class="med-pill pill-medium">Quick 3-step demo guide</span>
              </div>
              <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.85rem;margin-top:0.4rem;">
                <div><span class="med-step-num">1</span><b>Sign in as the clinic in need:</b> Pick <b>Asha Nagar PHC (Facility A)</b> at the very top — it runs out of Medicine X in ~4 days.</div>
                <div><span class="med-step-num">2</span><b>Request nearby stock:</b> Open <b>My Clinic</b> or <b>Connected Network Hub &rarr; Find Medicine Nearby</b> and request Medicine X from <b>Bharati General Hospital (Facility B)</b>.</div>
                <div><span class="med-step-num">3</span><b>Switch to the donor &amp; approve:</b> Switch <b>You are signed in as:</b> to <b>Bharati General Hospital (Facility B)</b>, open <b>Requests I Received</b>, sign off, and send the stock.</div>
              </div>
            </div>
            """
        )

        headline_text = (
            f"{preventable_count} stockouts we can still prevent this week"
            if preventable_count > 0
            else "All critical stockouts this week have been resolved"
        )
        total_wasted_units = int(expiry_df["predicted_wasted_units"].sum()) if not expiry_df.empty else 0
        total_wasted_val = float(expiry_df["predicted_wasted_value"].sum()) if not expiry_df.empty else 0.0
        best_prop = proposals_df.iloc[0] if not proposals_df.empty else None

        col_hero, col_k1, col_k2, col_k3 = st.columns([2.1, 1, 1, 1])
        with col_hero:
            render_html(
                f"""
                <div class="med-hero-stat">
                  <div class="med-kpi-label">Network Status &bull; Next 7 Days</div>
                  <div class="med-hero-number">{html.escape(headline_text)}</div>
                  <div class="med-muted">
                    {len(urgent_week_df)} low-stock alerts spotted across 8 clinics, with safe extra stock nearby ready to share.
                  </div>
                </div>
                """
            )
        with col_k1:
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Expiring Stock</div>
                  <div class="med-kpi-value">{total_wasted_units}</div>
                  <div class="med-kpi-sub">units likely wasted (₹{total_wasted_val:,.0f})</div>
                </div>
                """
            )
        with col_k2:
            active_reqs = [
                r
                for r in st.session_state["requests_list"]
                if r["status"] in ("Requested", "Approved", "In transit", "Counter-offered")
            ]
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Active Transfers</div>
                  <div class="med-kpi-value">{len(active_reqs)}</div>
                  <div class="med-kpi-sub">currently moving between clinics</div>
                </div>
                """
            )
        with col_k3:
            net_savings = float(proposals_df["total_benefit_value"].head(5).sum()) if not proposals_df.empty else 0.0
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Top-5 Match Value</div>
                  <div class="med-kpi-value">₹{net_savings:,.0f}</div>
                  <div class="med-kpi-sub">waste &amp; shortages avoided</div>
                </div>
                """
            )

        map_col, action_col = st.columns([1.45, 1.0], gap="large")
        with map_col:
            if best_prop is not None:
                lead_sentence = (
                    f"{best_prop['recipient_short']} will run out of {best_prop['medicine_name']} "
                    f"in {best_prop['recipient_days_left']:.1f} days, while {best_prop['donor_short']} "
                    f"is {best_prop['distance_km']:.1f} km away with extra stock."
                )
            else:
                lead_sentence = "Every open clinic across the 8-facility network has safe stock levels."
            render_chart_lead(lead_sentence)
            fig_map = _build_network_map(
                facilities_df, risk_df, proposals_df, closed_facilities, signed_in_id
            )
            st.plotly_chart(fig_map, use_container_width=True)

        with action_col:
            st.markdown("### Most urgent action right now")
            if best_prop is not None:
                cold_tag = (
                    pill_html("Cold-chain safe", "sky")
                    if best_prop["cold_chain"]
                    else pill_html("Standard courier", "medium")
                )
                render_html(
                    f"""
                    <div class="med-card risk-{best_prop['recipient_risk']}">
                      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                        {pill_html(f"{best_prop['recipient_risk']} &bull; {best_prop['recipient_days_left']:.1f}d left", best_prop['recipient_risk'])}
                        {cold_tag}
                      </div>
                      <h3 style="margin:0.15rem 0 0.35rem 0;">{html.escape(best_prop['medicine_name'])}</h3>
                      <p style="margin-bottom:0.55rem;">
                        Send <b>{int(best_prop['transfer_qty'])} {html.escape(best_prop['unit'])}</b> from
                        <b>{html.escape(best_prop['donor_short'])}</b> to <b>{html.escape(best_prop['recipient_short'])}</b>.
                      </p>
                      <div style="font-size:0.88rem;color:#5C6F72;line-height:1.6;">
                        &bull; Travel time: {int(best_prop['eta_minutes'])} mins ({best_prop['distance_km']:.1f} km) instead of waiting days for a supplier<br>
                        &bull; Expiry saved: {int(best_prop['units_saved_from_expiry'])} {html.escape(best_prop['unit'])} rescued before expiry<br>
                        &bull; Estimated savings: <b>₹{best_prop['total_benefit_value']:,.0f}</b> &bull; Match score {best_prop['match_score']:.0f}/100
                      </div>
                    </div>
                    """
                )

                # Never allow a facility to send a request to itself or for a different facility
                if signed_in_id == best_prop["recipient_id"] and best_prop["donor_id"] != signed_in_id:
                    if st.button(
                        f"Send request to {best_prop['donor_short']}",
                        type="primary",
                        use_container_width=True,
                        key="overview_req_btn",
                    ):
                        rec_med_row = risk_df[
                            (risk_df["facility_id"] == best_prop["recipient_id"])
                            & (risk_df["medicine_id"] == best_prop["medicine_id"])
                        ].iloc[0]
                        ok, msg = _send_request_from_ui(
                            signed_in_id=signed_in_id,
                            donor_id=best_prop["donor_id"],
                            donor_short=best_prop["donor_short"],
                            recipient_id=best_prop["recipient_id"],
                            recipient_short=best_prop["recipient_short"],
                            medicine_id=best_prop["medicine_id"],
                            medicine_name=best_prop["medicine_name"],
                            unit=best_prop["unit"],
                            quantity=int(best_prop["transfer_qty"]),
                            batch_id=best_prop["donor_batch_id"],
                            distance_km=float(best_prop["distance_km"]),
                            eta_minutes=int(best_prop["eta_minutes"]),
                            unit_cost=float(rec_med_row["unit_cost"]),
                            units_saved_from_expiry=int(best_prop["units_saved_from_expiry"]),
                            stockout_avoided=bool(best_prop["stockout_avoided"]),
                            requested_by_officer=signed_fac["authorised_officer"],
                        )
                        (st.success if ok else st.error)(msg)
                else:
                    if st.button(
                        f"Sign in as {best_prop['recipient_short']} to request this",
                        type="secondary",
                        use_container_width=True,
                        key="overview_switch_btn",
                    ):
                        st.session_state["nav_target_facility"] = best_prop["recipient_id"]
                        st.rerun()
            else:
                render_empty_state(
                    "No urgent shortages right now",
                    "Every clinic has comfortable safety stock. Use 'Test Scenarios (What-If)' in the sidebar to simulate spikes.",
                )

            if len(proposals_df) > 1:
                st.markdown("#### Next in line")
                shown_pairs = {(best_prop["recipient_id"], best_prop["medicine_id"])} if best_prop is not None else set()
                for _, row in proposals_df.iloc[1:].iterrows():
                    key = (row["recipient_id"], row["medicine_id"])
                    if key in shown_pairs:
                        continue
                    shown_pairs.add(key)
                    render_html(
                        f"""
                        <div class="med-card risk-{row['recipient_risk']}" style="padding:0.8rem 1rem;margin-bottom:0.55rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;">
                            <b>{html.escape(row['recipient_short'])} &bull; {html.escape(row['medicine_name'])}</b>
                            {pill_html(f"{row['recipient_days_left']:.1f}d left", row['recipient_risk'])}
                          </div>
                          <div class="med-muted" style="font-size:0.84rem;margin-top:0.2rem;">
                            Best helper: {html.escape(row['donor_short'])} ({int(row['transfer_qty'])} {html.escape(row['unit'])}, {int(row['eta_minutes'])} mins, saves ₹{row['total_benefit_value']:,.0f})
                          </div>
                        </div>
                        """
                    )
                    if len(shown_pairs) >= 3:
                        break

    # ==================================================================
    # PAGE 3: CONNECTED NETWORK HUB (3 clear tabs)
    # ==================================================================
    elif active_page == "Connected Network Hub":
        st.markdown(f"## Connected Network Hub — {signed_fac['short_name']}")

        # Clear 5-step sequence banner
        render_html(
            """
            <div class="med-flow-bar">
              <b>How sharing works:</b>
              <span><span class="med-step-num">1</span>Search</span> &rarr;
              <span><span class="med-step-num">2</span>Choose a clinic</span> &rarr;
              <span><span class="med-step-num">3</span>Send request</span> &rarr;
              <span><span class="med-step-num">4</span>Wait for approval</span> &rarr;
              <span><span class="med-step-num">5</span>Receive</span>
            </div>
            """
        )

        hub_tab = st.radio(
            "Hub Section",
            options=HUB_TABS,
            horizontal=True,
            label_visibility="collapsed",
            key="hub_subtab",
        )

        # --- TAB A: FIND MEDICINE NEARBY ---
        if hub_tab == "Find Medicine Nearby":
            st.caption(
                "Search for a medicine to see which nearby clinics have extra stock they are willing to share (full clinic stock stays private)."
            )

            med_ids = medicines_df["medicine_id"].tolist()
            med_name_map = medicines_df.set_index("medicine_id")["name"].to_dict()
            search_mid = st.selectbox(
                "Choose a medicine to search",
                options=med_ids,
                format_func=lambda m: med_name_map[m],
                key="hub_search_med",
            )
            med_info = medicines_df[medicines_df["medicine_id"] == search_mid].iloc[0]

            # Strictly exclude the signed-in facility so a clinic can never request from itself
            nearby = (
                surplus_df[
                    (surplus_df["medicine_id"] == search_mid)
                    & (surplus_df["facility_id"] != signed_in_id)
                ]
                if not surplus_df.empty
                else pd.DataFrame()
            )

            if nearby.empty:
                render_empty_state(
                    f"No nearby clinics have extra {med_info['name']} to share",
                    "Other clinics are holding their stock for their own patients right now.",
                )
            else:
                dist_sub = distance_df[distance_df["to_facility_id"] == signed_in_id].set_index(
                    "from_facility_id"
                )
                nearby = nearby.copy()
                nearby["distance_km"] = nearby["facility_id"].map(dist_sub["distance_km"])
                nearby["eta_minutes"] = nearby["facility_id"].map(dist_sub["travel_time_min"])
                nearby = nearby.sort_values(["earliest_days_to_expiry", "distance_km"])

                for _, donor in nearby.iterrows():
                    cold_ok = (not med_info["cold_chain"]) or bool(signed_fac["cold_chain_capable"])
                    render_html(
                        f"""
                        <div class="med-card risk-Safe">
                          <div style="display:flex;justify-content:space-between;align-items:center;">
                            <b>{html.escape(donor['facility_name'])}</b>
                            {pill_html(f"Can share: {int(donor['shareable_qty'])} {donor['unit']}", "Safe")}
                          </div>
                          <div class="med-muted" style="font-size:0.88rem;margin-top:0.25rem;">
                            Distance: {donor['distance_km']:.1f} km ({int(donor['eta_minutes'])} mins drive) &bull;
                            Shared batch expires: {html.escape(str(donor['earliest_expiry_date']))} ({int(donor['earliest_days_to_expiry'])} days left)
                          </div>
                        </div>
                        """
                    )
                    rc1, rc2 = st.columns([1.2, 1.5])
                    with rc1:
                        req_qty = st.number_input(
                            f"Amount to request ({med_info['unit']})",
                            min_value=1,
                            max_value=int(donor["shareable_qty"]),
                            value=min(12, int(donor["shareable_qty"])),
                            key=f"qty_{signed_in_id}_{donor['facility_id']}_{search_mid}",
                        )
                    with rc2:
                        st.write("")
                        if not cold_ok:
                            st.warning("Your clinic does not have cold-chain storage for this item.")
                        elif st.button(
                            f"Send request to {donor['facility_short']}",
                            key=f"req_{signed_in_id}_{donor['facility_id']}_{search_mid}",
                            type="primary",
                            use_container_width=True,
                        ):
                            ok, msg = _send_request_from_ui(
                                signed_in_id=signed_in_id,
                                donor_id=donor["facility_id"],
                                donor_short=donor["facility_short"],
                                recipient_id=signed_in_id,
                                recipient_short=signed_fac["short_name"],
                                medicine_id=search_mid,
                                medicine_name=med_info["name"],
                                unit=med_info["unit"],
                                quantity=int(req_qty),
                                batch_id=donor["earliest_batch_id"],
                                distance_km=float(donor["distance_km"]),
                                eta_minutes=int(donor["eta_minutes"]),
                                unit_cost=float(med_info["unit_cost"]),
                                units_saved_from_expiry=int(donor["donor_wasted_risk_units"]),
                                stockout_avoided=True,
                                requested_by_officer=signed_fac["authorised_officer"],
                            )
                            (st.success if ok else st.error)(msg)

        # --- TAB B: REQUESTS I SENT ---
        elif hub_tab == "Requests I Sent":
            st.caption(
                f"Track requests sent by {signed_fac['short_name']}, accept counter-offers, and confirm when stock arrives."
            )
            sent_reqs = [r for r in st.session_state["requests_list"] if r["recipient_id"] == signed_in_id]
            if not sent_reqs:
                render_empty_state(
                    f"{signed_fac['short_name']} hasn't sent any requests yet",
                    "Use 'Find Medicine Nearby' to ask a nearby clinic for extra stock.",
                )
            else:
                for req in sent_reqs:
                    rid = req["request_id"]
                    render_html(
                        f"""
                        <div class="med-card" style="padding:0.95rem 1.15rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;flex-wrap:wrap;gap:0.4rem;">
                            <b>{html.escape(rid)} &bull; Asking {html.escape(req['donor_short'])} for {int(req['approved_qty'])} {html.escape(req['unit'])} of {html.escape(req['medicine_name'])}</b>
                            <span class="med-muted" style="font-size:0.84rem;">{req['distance_km']:.1f} km ({int(req['eta_minutes'])} mins)</span>
                          </div>
                          <div style="margin:0.35rem 0;">{_render_status_tracker(req['status'])}</div>
                          <div class="med-muted" style="font-size:0.85rem;">{html.escape(req['note'] or 'Waiting for next step.')}</div>
                        </div>
                        """
                    )
                    if req["status"] == "Counter-offered":
                        if st.button(
                            f"Accept offer of {int(req['approved_qty'])} {req['unit']}",
                            key=f"sent_acc_{rid}",
                            type="primary",
                        ):
                            accept_counter_offer(
                                st.session_state["requests_list"],
                                st.session_state["audit_log"],
                                request_id=rid,
                                recipient_officer=signed_fac["authorised_officer"],
                                timestamp=_now_str(),
                            )
                            st.success("Offer accepted! Waiting for the donor clinic to send the courier.")
                            st.rerun()
                    elif req["status"] == "In transit":
                        if st.button(
                            f"Mark as received at {signed_fac['short_name']}",
                            key=f"sent_recv_{rid}",
                            type="primary",
                        ):
                            st.session_state["batches_df"], ok, msg = advance_transfer_status(
                                st.session_state["requests_list"],
                                st.session_state["audit_log"],
                                st.session_state["batches_df"],
                                request_id=rid,
                                next_status="Received",
                                officer_name=signed_fac["authorised_officer"],
                                timestamp=_now_str(),
                            )
                            if ok:
                                st.success(msg)
                                st.rerun()

        # --- TAB C: REQUESTS I RECEIVED ---
        elif hub_tab == "Requests I Received":
            st.caption(
                f"Review requests from other clinics asking {signed_fac['short_name']} for extra stock, sign off, and send deliveries."
            )
            received_reqs = [r for r in st.session_state["requests_list"] if r["donor_id"] == signed_in_id]
            if not received_reqs:
                render_empty_state(
                    f"No clinics are asking {signed_fac['short_name']} for stock right now",
                    "When another clinic requests your extra stock, it will show up here for your approval.",
                )
            else:
                for req in received_reqs:
                    rid = req["request_id"]
                    if req["status"] == "Requested":
                        render_html(
                            f"""
                            <div class="med-card risk-High">
                              <div style="display:flex;justify-content:space-between;align-items:center;">
                                <b>{html.escape(rid)}: {html.escape(req['recipient_short'])} is asking for {int(req['requested_qty'])} {html.escape(req['unit'])}</b>
                                {pill_html("Needs your reply", "High")}
                              </div>
                              <div class="med-muted" style="margin-top:0.25rem;">
                                Medicine: <b>{html.escape(req['medicine_name'])}</b> &bull; {req['distance_km']:.1f} km away ({int(req['eta_minutes'])} mins)<br>
                                Asked by {html.escape(req['requested_by'])} &bull; From batch {html.escape(req['batch_id'])}
                              </div>
                            </div>
                            """
                        )
                        auth_ok = st.checkbox(
                            f"Authorised officer sign-off ({signed_fac['authorised_officer']})",
                            value=True,
                            key=f"auth_{rid}",
                        )
                        offer_qty = st.number_input(
                            "Or offer a different amount",
                            min_value=1,
                            max_value=max(1, int(req["requested_qty"]) * 2),
                            value=max(1, int(req["requested_qty"]) - 2) if int(req["requested_qty"]) > 2 else 1,
                            key=f"counter_qty_{rid}",
                        )
                        b1, b2, b3 = st.columns(3)
                        with b1:
                            if st.button("Approve", key=f"app_{rid}", type="primary", use_container_width=True):
                                ok, msg = process_donor_decision(
                                    st.session_state["requests_list"],
                                    st.session_state["audit_log"],
                                    request_id=rid,
                                    decision="Approve",
                                    donor_officer=signed_fac["authorised_officer"],
                                    authorised_confirmed=auth_ok,
                                    timestamp=_now_str(),
                                )
                                (st.success if ok else st.error)(msg)
                                if ok:
                                    st.rerun()
                        with b2:
                            if st.button("Counter-offer", key=f"cnt_{rid}", use_container_width=True):
                                ok, msg = process_donor_decision(
                                    st.session_state["requests_list"],
                                    st.session_state["audit_log"],
                                    request_id=rid,
                                    decision="Counter-offer",
                                    donor_officer=signed_fac["authorised_officer"],
                                    authorised_confirmed=auth_ok,
                                    counter_qty=int(offer_qty),
                                    timestamp=_now_str(),
                                )
                                (st.success if ok else st.error)(msg)
                                if ok:
                                    st.rerun()
                        with b3:
                            if st.button("Decline", key=f"rej_{rid}", use_container_width=True):
                                ok, msg = process_donor_decision(
                                    st.session_state["requests_list"],
                                    st.session_state["audit_log"],
                                    request_id=rid,
                                    decision="Reject",
                                    donor_officer=signed_fac["authorised_officer"],
                                    authorised_confirmed=auth_ok,
                                    timestamp=_now_str(),
                                )
                                st.info(msg)
                                st.rerun()
                    else:
                        render_html(
                            f"""
                            <div class="med-card" style="padding:0.95rem 1.15rem;">
                              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;flex-wrap:wrap;gap:0.4rem;">
                                <b>{html.escape(rid)} &bull; Sending to {html.escape(req['recipient_short'])} ({int(req['approved_qty'])} {html.escape(req['unit'])} of {html.escape(req['medicine_name'])})</b>
                              </div>
                              <div style="margin:0.35rem 0;">{_render_status_tracker(req['status'])}</div>
                            </div>
                            """
                        )
                        if req["status"] == "Approved":
                            if st.button(
                                f"Send delivery now ({int(req['eta_minutes'])} mins ETA)",
                                key=f"disp_{rid}",
                                type="primary",
                            ):
                                st.session_state["batches_df"], ok, msg = advance_transfer_status(
                                    st.session_state["requests_list"],
                                    st.session_state["audit_log"],
                                    st.session_state["batches_df"],
                                    request_id=rid,
                                    next_status="In transit",
                                    officer_name=signed_fac["authorised_officer"],
                                    timestamp=_now_str(),
                                )
                                if ok:
                                    st.success(f"Delivery is on its way to {req['recipient_short']}.")
                                    st.rerun()

            with st.expander("Choose which batches your clinic shares with nearby clinics"):
                my_batches = expiry_df[expiry_df["facility_id"] == signed_in_id].head(8)
                for _, mb in my_batches.iterrows():
                    bid = mb["batch_id"]
                    cur_val = st.session_state["shared_overrides"].get(bid, bool(mb["shared_for_network"]))
                    new_val = st.checkbox(
                        f"{mb['medicine_name']} — Batch {bid} (expires {mb['expiry_date']})",
                        value=cur_val,
                        key=f"share_toggle_{bid}",
                    )
                    st.session_state["shared_overrides"][bid] = new_val

        st.divider()
        with st.expander("Activity Log (every request and approval)", expanded=False):
            audit_df = pd.DataFrame(st.session_state["audit_log"]).rename(
                columns={
                    "timestamp": "Time",
                    "request_id": "Request ID",
                    "actor_facility": "Clinic",
                    "authorised_officer": "Signed Off By",
                    "action": "Action",
                    "details": "Summary",
                }
            )
            st.dataframe(audit_df, use_container_width=True, hide_index=True)

    # ==================================================================
    # PAGE 4: FORECASTS & EXPIRING STOCK
    # ==================================================================
    elif active_page == "Forecasts & Expiring Stock":
        st.markdown("## Demand Forecasts & Expiring Stock")
        st.caption("See how long your current stock will last based on past daily usage and weekly patterns, plus batches at risk of expiring.")

        f_col1, f_col2 = st.columns(2)
        open_facs = [f for f in fac_options if f not in closed_facilities]
        with f_col1:
            sel_fid = st.selectbox(
                "Clinic",
                options=open_facs,
                format_func=lambda fid: fac_lookup[fid]["name"],
                index=open_facs.index(signed_in_id) if signed_in_id in open_facs else 0,
                key="fc_fac",
            )
        with f_col2:
            med_ids = medicines_df["medicine_id"].tolist()
            med_names = medicines_df.set_index("medicine_id")["name"].to_dict()
            sel_mid = st.selectbox(
                "Medicine",
                options=med_ids,
                format_func=lambda m: med_names[m],
                index=0,
                key="fc_med",
            )

        sub_risk = risk_df[(risk_df["facility_id"] == sel_fid) & (risk_df["medicine_id"] == sel_mid)] if not risk_df.empty else pd.DataFrame()
        curve = forecast_curves.get((sel_fid, sel_mid))

        if not sub_risk.empty and curve is not None:
            r0 = sub_risk.iloc[0]
            render_chart_lead(
                f"{r0['facility_short']} will run out of {r0['medicine_name']} in {r0['days_of_stock_left']:.1f} days "
                f"(holding {int(r0['current_stock'])} {r0['unit']}, using ~{r0['avg_daily_demand']:.1f}/day)."
            )

            hist = consumption_df[
                (consumption_df["facility_id"] == sel_fid) & (consumption_df["medicine_id"] == sel_mid)
            ].sort_values("date").tail(30)

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=hist["date"],
                    y=hist["units_consumed"],
                    mode="lines+markers",
                    name="Past daily usage (30 days)",
                    line=dict(color=PALETTE["ink"], width=2),
                    marker=dict(size=5, color=PALETTE["ink"]),
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([curve["date"].iloc[:30], curve["date"].iloc[:30][::-1]]),
                    y=pd.concat([curve["upper_units"].iloc[:30], curve["lower_units"].iloc[:30][::-1]]),
                    fill="toself",
                    fillcolor="rgba(15, 92, 92, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="Expected range",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=curve["date"].iloc[:30],
                    y=curve["forecast_units"].iloc[:30],
                    mode="lines",
                    name="Expected daily usage (next 30 days)",
                    line=dict(color=PALETTE["teal"], width=3),
                )
            )
            apply_plotly_theme(fig_fc, height=340)
            fig_fc.update_yaxes(title_text=f"Daily usage ({r0['unit']})")
            st.plotly_chart(fig_fc, use_container_width=True)
        else:
            render_empty_state(
                "Cold-chain medicine not stored at this clinic",
                "This clinic doesn't have a cold-chain fridge, so this item is stocked at nearby cold-chain clinics.",
            )

        st.markdown("### Medicines Running Low Across the Network")
        risk_filter = st.multiselect(
            "Show status levels",
            options=["Critical", "High", "Medium", "Safe"],
            default=["Critical", "High", "Medium"],
        )
        watch_df = risk_df[risk_df["risk_level"].isin(risk_filter)][
            [
                "facility_short",
                "medicine_name",
                "criticality",
                "current_stock",
                "unit",
                "avg_daily_demand",
                "days_of_stock_left",
                "predicted_stockout_date",
                "risk_level",
            ]
        ].rename(
            columns={
                "facility_short": "Clinic",
                "medicine_name": "Medicine",
                "criticality": "Importance",
                "current_stock": "On Shelf",
                "unit": "Unit",
                "avg_daily_demand": "Used / Day",
                "days_of_stock_left": "Days Left",
                "predicted_stockout_date": "Runs Out On",
                "risk_level": "Status",
            }
        )
        st.dataframe(watch_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Batches at Risk of Expiring Unused")
        st.caption("Oldest batches are used first. Any stock left over on the expiry date is flagged below.")
        at_risk_exp = expiry_df[expiry_df["predicted_wasted_units"] > 0].head(10) if not expiry_df.empty else pd.DataFrame()
        if at_risk_exp.empty:
            render_empty_state("No expiring waste expected", "All current batches will be used before their expiry dates.")
        else:
            top_exp = at_risk_exp.iloc[0]
            render_chart_lead(
                f"{top_exp['facility_short']} could lose {int(top_exp['predicted_wasted_units'])} {top_exp['unit']} "
                f"of {top_exp['medicine_name']} (worth ₹{top_exp['predicted_wasted_value']:,.0f}) unless shared or returned."
            )
            fig_exp = go.Figure()
            labels = at_risk_exp["facility_short"] + " • " + at_risk_exp["batch_id"]
            fig_exp.add_trace(
                go.Bar(
                    x=labels,
                    y=at_risk_exp["expected_consumed_before_expiry"],
                    name="Will be used in time",
                    marker_color=PALETTE["green"],
                )
            )
            fig_exp.add_trace(
                go.Bar(
                    x=labels,
                    y=at_risk_exp["predicted_wasted_units"],
                    name="Likely to expire unused",
                    marker_color=PALETTE["coral"],
                )
            )
            fig_exp.update_layout(barmode="stack")
            apply_plotly_theme(fig_exp, height=330)
            fig_exp.update_yaxes(title_text="Units in batch")
            st.plotly_chart(fig_exp, use_container_width=True)

        if not expiry_df.empty:
            exp_table = expiry_df[
                [
                    "batch_id",
                    "facility_short",
                    "medicine_name",
                    "quantity",
                    "days_to_expiry",
                    "expected_consumed_before_expiry",
                    "predicted_wasted_units",
                    "predicted_wasted_value",
                    "recommended_action",
                ]
            ].rename(
                columns={
                    "batch_id": "Batch",
                    "facility_short": "Clinic",
                    "medicine_name": "Medicine",
                    "quantity": "Held",
                    "days_to_expiry": "Days Until Expiry",
                    "expected_consumed_before_expiry": "Expected Use",
                    "predicted_wasted_units": "Likely Unused",
                    "predicted_wasted_value": "At-Risk Value (₹)",
                    "recommended_action": "Suggested Action",
                }
            )
            st.dataframe(exp_table.head(30), use_container_width=True, hide_index=True)

    # ==================================================================
    # PAGE 5: SMART ADVICE & ORDERING
    # ==================================================================
    elif active_page == "Smart Advice & Ordering":
        st.markdown("## Plain-English Shortage Advice")
        if risk_df.empty:
            render_empty_state(
                "All clinics are currently marked closed",
                "Re-open at least one clinic in the sidebar to see shortage advice and order plans.",
            )
        else:
            risk_choices = risk_df[risk_df["risk_level"].isin(["Critical", "High", "Medium"])]
            if risk_choices.empty:
                risk_choices = risk_df.head(5)

            choice_labels = [
                f"{r['facility_short']} — {r['medicine_name']} ({r['risk_level']}, {r['days_of_stock_left']:.1f} days left)"
                for _, r in risk_choices.iterrows()
            ]
            sel_idx = st.selectbox(
                "Pick a low-stock warning to read the full explanation",
                options=list(range(len(risk_choices))),
                format_func=lambda i: choice_labels[i],
                index=0,
            )
            chosen_row = risk_choices.iloc[sel_idx]
            insight = explain_risk_decision(
                chosen_row, risk_df, proposals_df, procurement_df, use_gemini=True
            )

            render_html(
                f"""
                <div class="med-card risk-{chosen_row['risk_level']}">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                    {pill_html(insight['source'], "sky")}
                    {pill_html(chosen_row['risk_level'], chosen_row['risk_level'])}
                  </div>
                  <h3 style="margin-top:0.2rem;">{html.escape(insight['headline'])}</h3>
                  <p><b>Why this is happening:</b> {html.escape(insight['why'])}</p>
                  <p><b>Clinics involved:</b> {html.escape(insight['which_facilities'])}</p>
                  <p style="margin-bottom:0;"><b>Best next step:</b> {html.escape(insight['best_action'])}</p>
                </div>
                """
            )

            st.markdown("#### Top 3 ways to handle this")
            opt_cols = st.columns(3)
            for col, opt in zip(opt_cols, insight["top_3_options"]):
                border_cls = "risk-Safe" if opt.get("recommended") else "risk-Medium"
                badge = (
                    pill_html("Best choice", "Safe")
                    if opt.get("recommended")
                    else pill_html(f"Option {opt['rank']}", "sky")
                )
                with col:
                    render_html(
                        f"""
                        <div class="med-card {border_cls}" style="min-height:195px;">
                          <div style="margin-bottom:0.45rem;">{badge}</div>
                          <h4 style="font-family:'Fraunces',serif;color:#0F5C5C;margin:0 0 0.4rem 0;">{html.escape(opt['title'])}</h4>
                          <p style="font-size:0.9rem;margin-bottom:0.55rem;">{html.escape(opt['summary'])}</p>
                          <div class="med-muted" style="font-size:0.83rem;">
                            <b>Time to arrive:</b> {html.escape(opt['eta'])}<br>
                            <b>Cost impact:</b> {html.escape(opt['cost_impact'])}
                          </div>
                        </div>
                        """
                    )

            st.divider()
            st.markdown("## Order Planner (Check Nearby Clinics First)")
            st.caption(
                "Before buying new stock from a supplier, MedLink checks if a nearby clinic can send extra stock faster and cheaper."
            )
            proc_view = procurement_df[procurement_df["strategy"] != "Healthy"][
                [
                    "facility_short",
                    "medicine_name",
                    "current_stock",
                    "incoming_qty",
                    "reorder_point",
                    "effective_lead_time_days",
                    "strategy",
                    "transfer_donor",
                    "transfer_option_qty",
                    "recommended_po_qty",
                    "transfer_vs_buy_savings",
                ]
            ].rename(
                columns={
                    "facility_short": "Clinic",
                    "medicine_name": "Medicine",
                    "current_stock": "On Shelf",
                    "incoming_qty": "On the Way",
                    "reorder_point": "Order When Under",
                    "effective_lead_time_days": "Supplier Wait (d)",
                    "strategy": "Best Plan",
                    "transfer_donor": "Helper Clinic",
                    "transfer_option_qty": "Get From Clinic",
                    "recommended_po_qty": "Order From Supplier",
                    "transfer_vs_buy_savings": "Saved vs Buying (₹)",
                }
            )
            st.dataframe(proc_view, use_container_width=True, hide_index=True)

    # ==================================================================
    # PAGE 6: IMPACT DASHBOARD
    # ==================================================================
    elif active_page == "Impact Dashboard":
        st.markdown("## Network Impact Dashboard")
        st.caption("What sharing surplus across nearby clinics has already saved, plus what is ready to save right now.")

        received = [r for r in st.session_state["requests_list"] if r["status"] == "Received"]
        realised_stockouts = sum(1 for r in received if r.get("stockout_avoided"))
        realised_units_saved = sum(int(r.get("units_saved_from_expiry", 0)) for r in received)
        realised_money_saved = sum(
            float(r.get("wastage_avoided_value", 0)) + float(r.get("stockout_avoided_value", 0))
            for r in received
        )
        avg_eta_min = (
            sum(int(r.get("eta_minutes", 20)) for r in received) / len(received)
            if received
            else float(proposals_df["eta_minutes"].head(5).mean()) if not proposals_df.empty else 22.0
        )

        dedup_props = (
            proposals_df.drop_duplicates(subset=["recipient_id", "medicine_id"])
            if not proposals_df.empty
            else pd.DataFrame()
        )
        potential_stockouts = int(dedup_props["stockout_avoided"].sum()) if not dedup_props.empty else 0
        potential_units_saved = int(dedup_props["units_saved_from_expiry"].sum()) if not dedup_props.empty else 0
        potential_money_saved = float(dedup_props["total_benefit_value"].sum()) if not dedup_props.empty else 0.0

        ic1, ic2, ic3, ic4 = st.columns(4)
        with ic1:
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Shortages Prevented</div>
                  <div class="med-kpi-value">{realised_stockouts} <span style="font-size:1rem;color:#5C6F72;">(+{potential_stockouts} ready)</span></div>
                  <div class="med-kpi-sub">completed + ready this week</div>
                </div>
                """
            )
        with ic2:
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Units Saved From Expiry</div>
                  <div class="med-kpi-value">{realised_units_saved} <span style="font-size:1rem;color:#5C6F72;">(+{potential_units_saved} ready)</span></div>
                  <div class="med-kpi-sub">rescued before going to waste</div>
                </div>
                """
            )
        with ic3:
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Money Saved</div>
                  <div class="med-kpi-value">₹{realised_money_saved:,.0f}</div>
                  <div class="med-kpi-sub">+₹{potential_money_saved:,.0f} ready to save</div>
                </div>
                """
            )
        with ic4:
            avg_supplier_hours = float(medicines_df["supplier_lead_time_days"].mean() + supplier_delay_days) * 24.0
            speed_gain = max(0.0, 100.0 * (1.0 - (avg_eta_min / 60.0) / avg_supplier_hours))
            render_html(
                f"""
                <div class="med-kpi-card">
                  <div class="med-kpi-label">Faster Delivery</div>
                  <div class="med-kpi-value">{speed_gain:.1f}% faster</div>
                  <div class="med-kpi-sub">{avg_eta_min:.0f} min clinic courier vs {avg_supplier_hours/24:.1f}d supplier</div>
                </div>
                """
            )

        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            render_chart_lead("Sharing between nearby clinics gets medicine there in ~30 minutes instead of waiting days.")
            fig_rt = go.Figure(
                data=[
                    go.Bar(
                        x=["Nearby Clinic Courier", "External Supplier"],
                        y=[round(avg_eta_min / 60.0, 2), round(avg_supplier_hours, 1)],
                        marker_color=[PALETTE["teal"], PALETTE["yellow"]],
                        text=[f"{avg_eta_min:.0f} mins", f"{avg_supplier_hours/24:.1f} days"],
                        textposition="auto",
                    )
                ]
            )
            apply_plotly_theme(fig_rt, height=320)
            fig_rt.update_yaxes(title_text="Delivery time (hours)")
            st.plotly_chart(fig_rt, use_container_width=True)

        with ch2:
            render_chart_lead("Total money saved by rescuing expiring batches and avoiding emergency orders.")
            fig_val = go.Figure(
                data=[
                    go.Bar(
                        x=["Already Saved", "Ready to Save"],
                        y=[realised_money_saved, potential_money_saved],
                        marker_color=[PALETTE["green"], PALETTE["coral"]],
                        text=[f"₹{realised_money_saved:,.0f}", f"₹{potential_money_saved:,.0f}"],
                        textposition="auto",
                    )
                ]
            )
            apply_plotly_theme(fig_val, height=320)
            fig_val.update_yaxes(title_text="Money saved (₹)")
            st.plotly_chart(fig_val, use_container_width=True)


if __name__ == "__main__":
    main()
