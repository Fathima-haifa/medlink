"""Unit tests for Phase 6: intelligent procurement & offline/online insights."""

from datetime import date

from data_gen import generate_all_data
from expiry import analyze_batch_expiry
from forecasting import compute_stockout_risks
from insights import explain_risk_decision
from procurement import compute_procurement_plan
from redistribution import compute_shareable_surplus, generate_transfer_proposals


def test_procurement_prefers_network_transfer_for_facility_a_med_x(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    risk_df, curves = compute_stockout_risks(
        data["facilities"], data["medicines"], data["consumption"], data["inventory_batches"], ref
    )
    expiry_df = analyze_batch_expiry(
        data["inventory_batches"], data["facilities"], data["medicines"], curves, ref
    )
    surplus_df = compute_shareable_surplus(risk_df, expiry_df, curves)
    proposals_df = generate_transfer_proposals(
        risk_df, surplus_df, data["facilities"], data["medicines"], data["distance_matrix"], curves
    )
    proc_df = compute_procurement_plan(
        risk_df, data["medicines"], data["incoming_orders"], proposals_df, curves, ref
    )

    row_ax = proc_df[(proc_df["facility_id"] == "FAC-A") & (proc_df["medicine_id"] == "MED-X")].iloc[0]
    assert "Transfer" in row_ax["strategy"]
    assert row_ax["transfer_option_qty"] > 0
    assert row_ax["transfer_vs_buy_savings"] > 0


def test_offline_insights_produces_plain_english_and_three_options(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    risk_df, curves = compute_stockout_risks(
        data["facilities"], data["medicines"], data["consumption"], data["inventory_batches"], ref
    )
    expiry_df = analyze_batch_expiry(
        data["inventory_batches"], data["facilities"], data["medicines"], curves, ref
    )
    surplus_df = compute_shareable_surplus(risk_df, expiry_df, curves)
    proposals_df = generate_transfer_proposals(
        risk_df, surplus_df, data["facilities"], data["medicines"], data["distance_matrix"], curves
    )
    proc_df = compute_procurement_plan(
        risk_df, data["medicines"], data["incoming_orders"], proposals_df, curves, ref
    )

    row_ax = risk_df[(risk_df["facility_id"] == "FAC-A") & (risk_df["medicine_id"] == "MED-X")].iloc[0]
    insight = explain_risk_decision(row_ax, risk_df, proposals_df, proc_df, use_gemini=False)

    assert insight["source"] == "Offline Rule Engine"
    assert "Asha Nagar PHC" in insight["headline"]
    assert "Medicine X" in insight["headline"]
    assert len(insight["top_3_options"]) == 3
    assert any(opt["recommended"] for opt in insight["top_3_options"])
