"""Unit tests for Phase 5: Connected Network Hub request, sign-off, and audit workflow."""

from datetime import date

import pytest

from data_gen import generate_all_data
from redistribution import (
    accept_counter_offer,
    advance_transfer_status,
    create_transfer_request,
    process_donor_decision,
)


def test_cannot_request_stock_from_self():
    requests_list = []
    audit_log = []
    with pytest.raises(ValueError, match="itself"):
        create_transfer_request(
            requests_list,
            audit_log,
            donor_id="FAC-B",
            donor_short="Bharati Hospital",
            recipient_id="FAC-B",
            recipient_short="Bharati Hospital",
            medicine_id="MED-X",
            medicine_name="Insulin Glargine (Medicine X)",
            unit="vials",
            quantity=10,
            batch_id="B-B-X-01",
            distance_km=0.0,
            eta_minutes=0,
            unit_cost=420.0,
            units_saved_from_expiry=5,
            stockout_avoided=True,
            requested_by_officer="Dr. Arjun Menon",
            timestamp="2026-12-06 12:00",
        )
    assert len(requests_list) == 0
    assert len(audit_log) == 0


def test_full_transfer_lifecycle_and_authorised_signoff(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)
    batches = data["inventory_batches"].copy()

    requests_list = []
    audit_log = []

    req = create_transfer_request(
        requests_list,
        audit_log,
        donor_id="FAC-B",
        donor_short="Bharati Hospital",
        recipient_id="FAC-A",
        recipient_short="Asha Nagar PHC",
        medicine_id="MED-X",
        medicine_name="Insulin Glargine (Medicine X)",
        unit="vials",
        quantity=13,
        batch_id="B-B-X-01",
        distance_km=5.1,
        eta_minutes=16,
        unit_cost=420.0,
        units_saved_from_expiry=13,
        stockout_avoided=True,
        requested_by_officer="Dr. Kavita Rao",
        timestamp="2026-12-05 19:30",
    )
    assert req["status"] == "Requested"

    # Must block approval without authorised personnel sign-off
    ok, msg = process_donor_decision(
        requests_list,
        audit_log,
        request_id=req["request_id"],
        decision="Approve",
        donor_officer="Dr. Arjun Menon",
        authorised_confirmed=False,
        timestamp="2026-12-05 19:32",
    )
    assert not ok
    assert "sign-off" in msg.lower()
    assert req["status"] == "Requested"

    # Counter-offer with sign-off -> Accept -> In transit -> Received
    ok, _ = process_donor_decision(
        requests_list,
        audit_log,
        request_id=req["request_id"],
        decision="Counter-offer",
        donor_officer="Dr. Arjun Menon",
        authorised_confirmed=True,
        counter_qty=12,
        timestamp="2026-12-05 19:33",
    )
    assert ok
    assert req["status"] == "Counter-offered"
    assert req["approved_qty"] == 12

    ok, _ = accept_counter_offer(
        requests_list,
        audit_log,
        request_id=req["request_id"],
        recipient_officer="Dr. Kavita Rao",
        timestamp="2026-12-05 19:34",
    )
    assert ok
    assert req["status"] == "Approved"

    batches, ok, _ = advance_transfer_status(
        requests_list,
        audit_log,
        batches,
        request_id=req["request_id"],
        next_status="In transit",
        officer_name="Dr. Arjun Menon",
        timestamp="2026-12-05 19:35",
    )
    assert ok
    assert req["status"] == "In transit"

    a_before = int(batches[(batches["facility_id"] == "FAC-A") & (batches["medicine_id"] == "MED-X")]["quantity"].sum())
    b_before = int(batches[(batches["facility_id"] == "FAC-B") & (batches["medicine_id"] == "MED-X")]["quantity"].sum())

    batches, ok, _ = advance_transfer_status(
        requests_list,
        audit_log,
        batches,
        request_id=req["request_id"],
        next_status="Received",
        officer_name="Dr. Kavita Rao",
        timestamp="2026-12-05 19:50",
    )
    assert ok
    assert req["status"] == "Received"

    a_after = int(batches[(batches["facility_id"] == "FAC-A") & (batches["medicine_id"] == "MED-X")]["quantity"].sum())
    b_after = int(batches[(batches["facility_id"] == "FAC-B") & (batches["medicine_id"] == "MED-X")]["quantity"].sum())
    assert a_after == a_before + 12
    assert b_after == b_before - 12
    assert len(audit_log) == 5
