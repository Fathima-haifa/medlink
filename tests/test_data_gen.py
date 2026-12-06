"""Unit tests for Phase 1: deterministic data generation and demo scenario."""

from datetime import date
import pandas as pd

from data_gen import generate_all_data, get_reference_date, load_data


def test_generate_all_data_shapes_and_demo_scenario(tmp_path):
    ref = date(2026, 12, 5)
    data = generate_all_data(output_dir=tmp_path, reference_date=ref)

    assert len(data["facilities"]) == 8
    assert len(data["distance_matrix"]) == 64
    assert len(data["medicines"]) == 20
    assert len(data["consumption"]) == 8 * 20 * 120

    # Verify CSVs were saved and load cleanly
    reloaded = load_data(tmp_path)
    assert len(reloaded["inventory_batches"]) == len(data["inventory_batches"])
    assert get_reference_date(reloaded["consumption"]) == ref

    # Verify exact demo stocks for A, B, C across X, Y, Z
    batches = reloaded["inventory_batches"]
    stock = batches.groupby(["facility_id", "medicine_id"])["quantity"].sum().to_dict()

    assert stock[("FAC-A", "MED-X")] == 5
    assert stock[("FAC-B", "MED-X")] == 100
    assert stock[("FAC-C", "MED-X")] == 20

    assert stock[("FAC-A", "MED-Y")] == 80
    assert stock[("FAC-B", "MED-Y")] == 10
    assert stock[("FAC-C", "MED-Y")] == 15

    assert stock[("FAC-A", "MED-Z")] == 20
    assert stock[("FAC-B", "MED-Z")] == 15
    assert stock[("FAC-C", "MED-Z")] == 120


def test_deterministic_seed(tmp_path):
    ref = date(2026, 12, 5)
    d1 = generate_all_data(output_dir=tmp_path / "run1", seed=42, reference_date=ref)
    d2 = generate_all_data(output_dir=tmp_path / "run2", seed=42, reference_date=ref)
    pd.testing.assert_frame_equal(d1["consumption"], d2["consumption"])
    pd.testing.assert_frame_equal(d1["inventory_batches"], d2["inventory_batches"])
