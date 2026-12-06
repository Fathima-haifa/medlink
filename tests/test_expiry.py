"""Unit tests for Phase 3: batch-level FEFO expiry intelligence."""

from datetime import date

from data_gen import generate_all_data
from expiry import analyze_batch_expiry
from forecasting import compute_stockout_risks


def test_facility_b_medicine_x_batch_flags_wastage_and_transfer(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    _, curves = compute_stockout_risks(
        data["facilities"],
        data["medicines"],
        data["consumption"],
        data["inventory_batches"],
        reference_date=ref,
    )
    expiry_df = analyze_batch_expiry(
        data["inventory_batches"],
        data["facilities"],
        data["medicines"],
        curves,
        reference_date=ref,
    )

    bx1 = expiry_df[expiry_df["batch_id"] == "B-B-X-01"].iloc[0]
    assert bx1["quantity"] == 45
    assert bx1["days_to_expiry"] == 14
    assert bx1["predicted_wasted_units"] >= 12
    assert bx1["predicted_wasted_value"] > 0
    assert bx1["recommended_action"] == "Transfer"

    bx2 = expiry_df[expiry_df["batch_id"] == "B-B-X-02"].iloc[0]
    assert bx2["predicted_wasted_units"] == 0


def test_short_expiry_batch_recommends_return_to_supplier(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)
    _, curves = compute_stockout_risks(
        data["facilities"], data["medicines"], data["consumption"], data["inventory_batches"], ref
    )

    batches = data["inventory_batches"].copy()
    # Force one batch to expire in 5 days with large excess
    batches.loc[batches["batch_id"] == "B-B-X-01", "expiry_date"] = "2026-12-10"

    expiry_df = analyze_batch_expiry(
        batches, data["facilities"], data["medicines"], curves, ref
    )
    bx1 = expiry_df[expiry_df["batch_id"] == "B-B-X-01"].iloc[0]
    assert bx1["recommended_action"] == "Return to supplier"
