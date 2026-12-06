"""Unit tests for Phase 4: smart redistribution engine."""

from datetime import date

from data_gen import generate_all_data
from expiry import analyze_batch_expiry
from forecasting import compute_stockout_risks
from redistribution import compute_shareable_surplus, generate_transfer_proposals


def test_facility_b_to_a_medicine_x_top_proposal(tmp_path):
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
        risk_df,
        surplus_df,
        data["facilities"],
        data["medicines"],
        data["distance_matrix"],
        curves,
    )

    ax_props = proposals_df[
        (proposals_df["recipient_id"] == "FAC-A") & (proposals_df["medicine_id"] == "MED-X")
    ]
    assert not ax_props.empty
    top = ax_props.iloc[0]
    assert top["donor_id"] == "FAC-B"
    assert top["transfer_qty"] > 0
    assert top["units_saved_from_expiry"] > 0
    assert top["wastage_avoided_value"] > 0
    assert top["stockout_avoided"] is True or bool(top["stockout_avoided"]) is True


def test_donor_never_puts_self_at_risk(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    risk_df, curves = compute_stockout_risks(
        data["facilities"], data["medicines"], data["consumption"], data["inventory_batches"], ref
    )
    expiry_df = analyze_batch_expiry(
        data["inventory_batches"], data["facilities"], data["medicines"], curves, ref
    )
    surplus_df = compute_shareable_surplus(risk_df, expiry_df, curves)

    # Verify remaining stock after maximum shareable transfer always covers protected buffer
    for _, row in surplus_df.iterrows():
        remaining = row["_internal_donor_stock"] - row["shareable_qty"]
        assert remaining >= row["_internal_protected_stock"] - 1e-6


def test_cold_chain_incompatibility_blocks_non_cold_chain_facility(tmp_path):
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
        risk_df,
        surplus_df,
        data["facilities"],
        data["medicines"],
        data["distance_matrix"],
        curves,
    )

    # FAC-E lacks cold-chain capability, so it must never appear in cold-chain proposals
    cold_e = proposals_df[
        (proposals_df["cold_chain"] == True)  # noqa: E712
        & ((proposals_df["donor_id"] == "FAC-E") | (proposals_df["recipient_id"] == "FAC-E"))
    ]
    assert cold_e.empty
