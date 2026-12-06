"""Unit tests for Phase 2: seasonal exponential smoothing & stockout risk."""

from datetime import date

from data_gen import generate_all_data
from forecasting import classify_risk, compute_stockout_risks


def test_facility_a_medicine_x_stockout_in_about_4_days(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    risk_df, curves = compute_stockout_risks(
        data["facilities"],
        data["medicines"],
        data["consumption"],
        data["inventory_batches"],
        reference_date=ref,
    )

    row_ax = risk_df[(risk_df["facility_id"] == "FAC-A") & (risk_df["medicine_id"] == "MED-X")].iloc[0]
    assert row_ax["current_stock"] == 5
    assert 3.0 <= row_ax["days_of_stock_left"] <= 5.0
    assert row_ax["risk_level"] == "Critical"
    assert row_ax["days_left_min"] <= row_ax["days_of_stock_left"] <= row_ax["days_left_max"]

    curve = curves[("FAC-A", "MED-X")]
    assert len(curve) == 45
    assert (curve["lower_units"] <= curve["forecast_units"]).all()
    assert (curve["forecast_units"] <= curve["upper_units"]).all()


def test_critical_medicines_weighted_higher():
    assert classify_risk(5.0, "Critical") == "Critical"
    assert classify_risk(5.0, "High") == "High"
    assert classify_risk(5.0, "Normal") == "Medium"


def test_demand_spike_reduces_days_left(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    base_df, _ = compute_stockout_risks(
        data["facilities"], data["medicines"], data["consumption"], data["inventory_batches"], ref
    )
    spike_df, _ = compute_stockout_risks(
        data["facilities"],
        data["medicines"],
        data["consumption"],
        data["inventory_batches"],
        ref,
        demand_spike_pct=50.0,
    )

    base_days = base_df[(base_df["facility_id"] == "FAC-A") & (base_df["medicine_id"] == "MED-X")]["days_of_stock_left"].iloc[0]
    spike_days = spike_df[(spike_df["facility_id"] == "FAC-A") & (spike_df["medicine_id"] == "MED-X")]["days_of_stock_left"].iloc[0]
    assert spike_days < base_days
