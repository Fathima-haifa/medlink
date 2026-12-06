"""Deterministic simulated data generator for MedLink.

Generates 8 healthcare facilities, a road distance matrix, 20 essential medicines,
120 days of daily consumption with weekday seasonality/trends/spikes, batch-level
inventory with expiry dates, and incoming supplier orders.
"""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SEED = 42
NUM_DAYS = 120
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


FACILITIES_SPEC = [
    {
        "facility_id": "FAC-A",
        "code": "A",
        "name": "Asha Nagar PHC (Facility A)",
        "short_name": "Asha Nagar PHC",
        "facility_type": "PHC",
        "zone": "West Zone",
        "latitude": 12.9780,
        "longitude": 77.5720,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Kavita Rao",
        "scale_factor": 0.85,
    },
    {
        "facility_id": "FAC-B",
        "code": "B",
        "name": "Bharati General Hospital (Facility B)",
        "short_name": "Bharati Hospital",
        "facility_type": "Hospital",
        "zone": "Central North",
        "latitude": 12.9910,
        "longitude": 77.6040,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Arjun Menon",
        "scale_factor": 1.45,
    },
    {
        "facility_id": "FAC-C",
        "code": "C",
        "name": "Chandra Care Clinic (Facility C)",
        "short_name": "Chandra Clinic",
        "facility_type": "Clinic",
        "zone": "South East",
        "latitude": 12.9480,
        "longitude": 77.6180,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Meera Iyer",
        "scale_factor": 1.00,
    },
    {
        "facility_id": "FAC-D",
        "code": "D",
        "name": "Deccan Medical Centre",
        "short_name": "Deccan Medical",
        "facility_type": "Hospital",
        "zone": "North West",
        "latitude": 13.0120,
        "longitude": 77.5560,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Suresh Kulkarni",
        "scale_factor": 1.50,
    },
    {
        "facility_id": "FAC-E",
        "code": "E",
        "name": "Ekta Community Clinic",
        "short_name": "Ekta Clinic",
        "facility_type": "Clinic",
        "zone": "South West",
        "latitude": 12.9310,
        "longitude": 77.5420,
        "cold_chain_capable": False,
        "authorised_officer": "Nurse Priya Nair",
        "scale_factor": 0.75,
    },
    {
        "facility_id": "FAC-F",
        "code": "F",
        "name": "Fathima Rural PHC",
        "short_name": "Fathima PHC",
        "facility_type": "PHC",
        "zone": "Outer North",
        "latitude": 13.0350,
        "longitude": 77.6480,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Imtiaz Khan",
        "scale_factor": 0.90,
    },
    {
        "facility_id": "FAC-G",
        "code": "G",
        "name": "Gokhale Memorial Hospital",
        "short_name": "Gokhale Hospital",
        "facility_type": "Hospital",
        "zone": "East Zone",
        "latitude": 12.9610,
        "longitude": 77.6520,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Ananya Deshmukh",
        "scale_factor": 1.35,
    },
    {
        "facility_id": "FAC-H",
        "code": "H",
        "name": "Harbour Point Clinic",
        "short_name": "Harbour Clinic",
        "facility_type": "Clinic",
        "zone": "Outer South",
        "latitude": 12.9120,
        "longitude": 77.6340,
        "cold_chain_capable": True,
        "authorised_officer": "Dr. Vikram Shetty",
        "scale_factor": 0.80,
    },
]


MEDICINES_SPEC = [
    ("MED-X", "Insulin Glargine (Medicine X)", "Endocrine", "vials", "Critical", 420.0, True, 7, 1.5),
    ("MED-Y", "Amoxicillin 500mg (Medicine Y)", "Antibiotic", "packs", "High", 140.0, False, 5, 1.8),
    ("MED-Z", "Paracetamol IV 1g (Medicine Z)", "Analgesic", "bottles", "Normal", 95.0, False, 4, 2.0),
    ("MED-04", "Oxytocin 10 IU", "Maternal", "ampoules", "Critical", 85.0, True, 6, 1.4),
    ("MED-05", "Epinephrine 1mg/mL", "Emergency", "ampoules", "Critical", 110.0, False, 5, 1.1),
    ("MED-06", "Ceftriaxone 1g IV", "Antibiotic", "vials", "High", 165.0, False, 5, 1.9),
    ("MED-07", "ORS WHO Sachets", "Hydration", "sachets", "Normal", 18.0, False, 3, 4.2),
    ("MED-08", "Metformin 500mg", "Endocrine", "strips", "Normal", 45.0, False, 4, 3.0),
    ("MED-09", "Amlodipine 5mg", "Cardiovascular", "strips", "Normal", 52.0, False, 4, 2.8),
    ("MED-10", "Salbutamol Inhaler", "Respiratory", "inhalers", "High", 210.0, False, 6, 1.3),
    ("MED-11", "Azithromycin 500mg", "Antibiotic", "packs", "High", 130.0, False, 5, 2.0),
    ("MED-12", "Heparin 5000 IU", "Emergency", "vials", "Critical", 310.0, False, 7, 1.0),
    ("MED-13", "Tetanus Toxoid Vaccine", "Vaccine", "vials", "High", 190.0, True, 8, 1.2),
    ("MED-14", "Pediatric Zinc 20mg", "Pediatric", "strips", "Normal", 35.0, False, 4, 2.5),
    ("MED-15", "Ondansetron 4mg IV", "Gastro", "ampoules", "Normal", 60.0, False, 4, 2.1),
    ("MED-16", "Atorvastatin 20mg", "Cardiovascular", "strips", "Normal", 75.0, False, 4, 2.4),
    ("MED-17", "Diazepam 5mg/mL", "Emergency", "ampoules", "High", 90.0, False, 6, 0.9),
    ("MED-18", "Ringer's Lactate 500mL", "Fluids", "bags", "Critical", 70.0, False, 3, 3.2),
    ("MED-19", "Artesunate 60mg IV", "Antimalarial", "vials", "Critical", 280.0, False, 7, 0.9),
    ("MED-20", "Measles-Rubella Vaccine", "Vaccine", "vials", "High", 240.0, True, 9, 1.1),
]


# Exact demo baseline daily demand (units/day) for deterministic demo pairs
DEMO_DEMAND_OVERRIDES: Dict[Tuple[str, str], float] = {
    ("FAC-A", "MED-X"): 1.25,  # stock=5 -> ~4.0 days left
    ("FAC-B", "MED-X"): 1.80,  # stock=100 (45 exp in 14d -> ~20 wasted; large surplus)
    ("FAC-C", "MED-X"): 1.60,  # stock=20 -> ~12.5 days left
    ("FAC-A", "MED-Y"): 1.50,  # stock=80 -> surplus + expiry risk
    ("FAC-B", "MED-Y"): 2.00,  # stock=10 -> ~5.0 days left (High risk)
    ("FAC-C", "MED-Y"): 1.40,  # stock=15 -> ~10.7 days left
    ("FAC-A", "MED-Z"): 1.50,  # stock=20 -> ~13.3 days left
    ("FAC-B", "MED-Z"): 2.40,  # stock=15 -> ~6.2 days left
    ("FAC-C", "MED-Z"): 2.00,  # stock=120 -> surplus + expiry risk
    # Two extra crisp network scenarios so headline shows ~3 preventable stockouts this week
    ("FAC-F", "MED-04"): 1.60,  # Oxytocin Critical, stock=5 -> ~3.1 days
    ("FAC-D", "MED-18"): 4.80,  # Ringer's Lactate Critical, stock=22 -> ~4.6 days
    ("FAC-G", "MED-05"): 1.80,  # Epinephrine Critical, stock=9 -> ~5.0 days
}


# Exact demo stock quantities and batch splits: (facility_id, medicine_id) -> [(qty, days_to_expiry)]
DEMO_BATCH_OVERRIDES: Dict[Tuple[str, str], List[Tuple[int, int]]] = {
    ("FAC-A", "MED-X"): [(5, 45)],
    ("FAC-B", "MED-X"): [(45, 14), (55, 115)],
    ("FAC-C", "MED-X"): [(20, 60)],
    ("FAC-A", "MED-Y"): [(35, 18), (45, 120)],
    ("FAC-B", "MED-Y"): [(10, 50)],
    ("FAC-C", "MED-Y"): [(15, 75)],
    ("FAC-A", "MED-Z"): [(20, 65)],
    ("FAC-B", "MED-Z"): [(15, 48)],
    ("FAC-C", "MED-Z"): [(50, 22), (70, 140)],
    # Extra realistic alerts + donors
    ("FAC-F", "MED-04"): [(5, 42)],
    ("FAC-B", "MED-04"): [(40, 16), (35, 110)],
    ("FAC-D", "MED-18"): [(22, 55)],
    ("FAC-G", "MED-18"): [(95, 24), (80, 130)],
    ("FAC-G", "MED-05"): [(9, 48)],
    ("FAC-D", "MED-05"): [(38, 19), (30, 95)],
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def build_facilities_df() -> pd.DataFrame:
    """Return the 8 facilities dataframe."""
    rows = []
    for f in FACILITIES_SPEC:
        rows.append(
            {
                "facility_id": f["facility_id"],
                "code": f["code"],
                "name": f["name"],
                "short_name": f["short_name"],
                "facility_type": f["facility_type"],
                "zone": f["zone"],
                "latitude": f["latitude"],
                "longitude": f["longitude"],
                "cold_chain_capable": f["cold_chain_capable"],
                "authorised_officer": f["authorised_officer"],
            }
        )
    return pd.DataFrame(rows)


def build_distance_matrix_df(facilities_df: pd.DataFrame) -> pd.DataFrame:
    """Build pairwise road distance (km) and transport time (minutes) matrix."""
    rows = []
    records = facilities_df.to_dict("records")
    for src in records:
        for dst in records:
            if src["facility_id"] == dst["facility_id"]:
                dist_km = 0.0
                time_min = 0
            else:
                straight = _haversine_km(
                    src["latitude"], src["longitude"], dst["latitude"], dst["longitude"]
                )
                dist_km = round(straight * 1.35, 1)
                # Urban/peri-urban medical courier ~26 km/h + 4 min dispatch handoff
                time_min = max(8, int(round((dist_km / 26.0) * 60 + 4)))
            rows.append(
                {
                    "from_facility_id": src["facility_id"],
                    "to_facility_id": dst["facility_id"],
                    "distance_km": dist_km,
                    "travel_time_min": time_min,
                }
            )
    return pd.DataFrame(rows)


def build_medicines_df() -> pd.DataFrame:
    """Return the 20 essential medicines dataframe."""
    rows = []
    for med in MEDICINES_SPEC:
        rows.append(
            {
                "medicine_id": med[0],
                "name": med[1],
                "category": med[2],
                "unit": med[3],
                "criticality": med[4],
                "unit_cost": med[5],
                "cold_chain": med[6],
                "supplier_lead_time_days": med[7],
                "base_daily_demand": med[8],
            }
        )
    return pd.DataFrame(rows)


def build_consumption_df(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    reference_date: date,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 120 days of daily consumption with weekly seasonality, trend, and spikes."""
    start_date = reference_date - timedelta(days=NUM_DAYS)
    dates = [start_date + timedelta(days=i) for i in range(NUM_DAYS)]
    # Weekday multipliers (Mon=0 ... Sun=6): clinics busier Mon-Fri, quieter Sun
    weekday_mult = [1.14, 1.12, 1.08, 1.05, 1.10, 0.88, 0.63]

    scale_map = {f["facility_id"]: f["scale_factor"] for f in FACILITIES_SPEC}
    rows = []

    for _, fac in facilities_df.iterrows():
        fid = fac["facility_id"]
        f_scale = scale_map[fid]
        for _, med in medicines_df.iterrows():
            mid = med["medicine_id"]
            if not fac["cold_chain_capable"] and med["cold_chain"]:
                # Non-cold-chain clinic holds zero cold-chain stock and minimal consumption
                for d in dates:
                    rows.append(
                        {
                            "date": d.isoformat(),
                            "facility_id": fid,
                            "medicine_id": mid,
                            "units_consumed": 0,
                        }
                    )
                continue

            is_demo = (fid, mid) in DEMO_DEMAND_OVERRIDES
            if is_demo:
                target_mean = DEMO_DEMAND_OVERRIDES[(fid, mid)]
                trend_slope = 0.08
                spike_prob = 0.02
            else:
                target_mean = max(0.5, med["base_daily_demand"] * f_scale * rng.uniform(0.8, 1.25))
                trend_slope = rng.uniform(-0.08, 0.16)
                spike_prob = 0.03

            # Keep last 7 days smooth for demo pairs so predicted days-left stays exact
            for idx, d in enumerate(dates):
                progress = idx / max(1, NUM_DAYS - 1)
                w_mult = weekday_mult[d.weekday()]
                trend_factor = 1.0 + trend_slope * (progress - 0.5)
                lam = max(0.2, target_mean * w_mult * trend_factor)

                if not (is_demo and idx >= NUM_DAYS - 14) and rng.random() < spike_prob:
                    lam *= rng.uniform(1.7, 2.3)

                if is_demo and idx >= NUM_DAYS - 21:
                    # Deterministic rounding pattern over last 21 days so forecast matches target_mean closely
                    base_val = target_mean * w_mult
                    frac = base_val - math.floor(base_val)
                    units = int(math.floor(base_val) + (1 if ((idx * 7 + len(fid)) % 10) < int(round(frac * 10)) else 0))
                else:
                    units = int(rng.poisson(lam))

                rows.append(
                    {
                        "date": d.isoformat(),
                        "facility_id": fid,
                        "medicine_id": mid,
                        "units_consumed": units,
                    }
                )

    return pd.DataFrame(rows)


def build_inventory_batches_df(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    reference_date: date,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create batch-level inventory with expiry dates and sharing preferences."""
    recent_cutoff = (reference_date - timedelta(days=30)).isoformat()
    recent_avg = (
        consumption_df[consumption_df["date"] >= recent_cutoff]
        .groupby(["facility_id", "medicine_id"])["units_consumed"]
        .mean()
        .to_dict()
    )

    rows = []
    batch_seq = 100

    for _, fac in facilities_df.iterrows():
        fid = fac["facility_id"]
        f_code = fac["code"]
        for _, med in medicines_df.iterrows():
            mid = med["medicine_id"]
            if not fac["cold_chain_capable"] and med["cold_chain"]:
                continue

            avg_d = max(0.5, float(recent_avg.get((fid, mid), 1.0)))

            if (fid, mid) in DEMO_BATCH_OVERRIDES:
                batch_specs = DEMO_BATCH_OVERRIDES[(fid, mid)]
            else:
                # Generate healthy stock (12-26 days) with occasional surplus & expiry
                roll = rng.random()
                if roll < 0.16:
                    # Mild surplus with one shorter-expiry batch
                    q1 = max(8, int(round(avg_d * rng.uniform(14, 22))))
                    q2 = max(10, int(round(avg_d * rng.uniform(14, 24))))
                    batch_specs = [(q1, int(rng.integers(18, 32))), (q2, int(rng.integers(95, 160)))]
                elif roll < 0.24:
                    # Tight stock (7-10 days)
                    q1 = max(5, int(round(avg_d * rng.uniform(7.5, 10.5))))
                    batch_specs = [(q1, int(rng.integers(45, 110)))]
                else:
                    q1 = max(6, int(round(avg_d * rng.uniform(11, 18))))
                    q2 = max(6, int(round(avg_d * rng.uniform(8, 16))))
                    batch_specs = [(q1, int(rng.integers(55, 105))), (q2, int(rng.integers(120, 210)))]

            for b_idx, (qty, exp_days) in enumerate(batch_specs, start=1):
                batch_seq += 1
                exp_date = (reference_date + timedelta(days=exp_days)).isoformat()
                # Facilities opt in to share excess stock (privacy-preserving: full stock stays private)
                shared = True
                rows.append(
                    {
                        "batch_id": f"B-{f_code}-{mid.split('-')[1]}-{b_idx:02d}",
                        "facility_id": fid,
                        "medicine_id": mid,
                        "quantity": int(qty),
                        "expiry_date": exp_date,
                        "unit_cost": float(med["unit_cost"]),
                        "shared_for_network": shared,
                    }
                )

    return pd.DataFrame(rows)


def build_incoming_orders_df(reference_date: date) -> pd.DataFrame:
    """Create simulated incoming supplier orders for procurement planning."""
    orders = [
        # Facility A has a delayed supplier PO for MED-X arriving in 9 days (too late for 4-day stockout!)
        ("PO-901", "FAC-A", "MED-X", 30, -3, 9, "Delayed"),
        ("PO-902", "FAC-C", "MED-X", 25, -2, 5, "In Transit"),
        ("PO-903", "FAC-B", "MED-06", 40, -1, 4, "In Transit"),
        ("PO-904", "FAC-E", "MED-07", 80, -1, 2, "In Transit"),
        ("PO-905", "FAC-H", "MED-10", 20, 0, 6, "Scheduled"),
    ]
    rows = []
    for oid, fid, mid, qty, ord_offset, arr_offset, status in orders:
        rows.append(
            {
                "order_id": oid,
                "facility_id": fid,
                "medicine_id": mid,
                "quantity": qty,
                "ordered_date": (reference_date + timedelta(days=ord_offset)).isoformat(),
                "expected_arrival_date": (reference_date + timedelta(days=arr_offset)).isoformat(),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def generate_all_data(
    output_dir: Optional[Path | str] = None,
    seed: int = SEED,
    reference_date: Optional[date] = None,
) -> Dict[str, pd.DataFrame]:
    """Generate all MedLink CSV datasets deterministically and return them as DataFrames."""
    out_path = Path(output_dir) if output_dir else DEFAULT_DATA_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    ref_date = reference_date or date.today()
    rng = np.random.default_rng(seed)

    facilities_df = build_facilities_df()
    distance_df = build_distance_matrix_df(facilities_df)
    medicines_df = build_medicines_df()
    consumption_df = build_consumption_df(facilities_df, medicines_df, ref_date, rng)
    batches_df = build_inventory_batches_df(facilities_df, medicines_df, consumption_df, ref_date, rng)
    incoming_df = build_incoming_orders_df(ref_date)

    facilities_df.to_csv(out_path / "facilities.csv", index=False)
    distance_df.to_csv(out_path / "distance_matrix.csv", index=False)
    medicines_df.to_csv(out_path / "medicines.csv", index=False)
    consumption_df.to_csv(out_path / "consumption.csv", index=False)
    batches_df.to_csv(out_path / "inventory_batches.csv", index=False)
    incoming_df.to_csv(out_path / "incoming_orders.csv", index=False)

    return {
        "facilities": facilities_df,
        "distance_matrix": distance_df,
        "medicines": medicines_df,
        "consumption": consumption_df,
        "inventory_batches": batches_df,
        "incoming_orders": incoming_df,
    }


def load_data(data_dir: Optional[Path | str] = None) -> Dict[str, pd.DataFrame]:
    """Load CSV datasets from disk, generating them first if missing."""
    path = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    required = [
        "facilities.csv",
        "distance_matrix.csv",
        "medicines.csv",
        "consumption.csv",
        "inventory_batches.csv",
        "incoming_orders.csv",
    ]
    if not all((path / fname).exists() for fname in required):
        return generate_all_data(output_dir=path)

    return {
        "facilities": pd.read_csv(path / "facilities.csv"),
        "distance_matrix": pd.read_csv(path / "distance_matrix.csv"),
        "medicines": pd.read_csv(path / "medicines.csv"),
        "consumption": pd.read_csv(path / "consumption.csv"),
        "inventory_batches": pd.read_csv(path / "inventory_batches.csv"),
        "incoming_orders": pd.read_csv(path / "incoming_orders.csv"),
    }


def get_reference_date(consumption_df: pd.DataFrame) -> date:
    """Infer the analysis reference date (day after latest consumption record)."""
    max_date = pd.to_datetime(consumption_df["date"]).max().date()
    return max_date + timedelta(days=1)


if __name__ == "__main__":
    data = generate_all_data()
    print("Generated MedLink datasets in", DEFAULT_DATA_DIR)
    for k, df in data.items():
        print(f"  {k}: {len(df)} rows")
