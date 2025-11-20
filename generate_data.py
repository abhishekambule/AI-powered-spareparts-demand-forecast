"""Generate synthetic spare parts transactions (daily usage) and save CSV with ~200 rows."""
import random
from datetime import datetime, timedelta
import csv
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)
OUT_CSV = os.path.join(OUT, "synthetic_spareparts.csv")

SKUS = [
    ("BRG-001", 1200.0, 7, "High", "bearing_failure"),
    ("FLT-002", 450.0, 14, "Medium", "filter_clog"),
    ("BELT-01", 220.0, 5, "Low", "belt_wear"),
    ("SEAL-09", 80.0, 10, "Medium", "seal_leak"),
    ("PUMP-3", 5400.0, 21, "High", "pump_seize"),
    ("VALVE-2", 760.0, 10, "Medium", "valve_stuck"),
    ("RING-11", 150.0, 6, "Low", "ring_wear"),
    ("O-RING", 30.0, 4, "Low", "o-ring_fail"),
    ("GASKET", 95.0, 7, "Medium", "gasket_fail"),
    ("FUSE-5", 25.0, 3, "Low", "electrical_fault"),
]

PLANTS = ["PLANT_A", "PLANT_B"]
START = datetime(2024, 1, 1)
DAYS = 200  # ~200 rows across SKUs and days

rows = []
date = START
for d in range(DAYS):
    for plant in PLANTS:
        for sku, unit_cost, lead_time, criticality, failure in SKUS:
            base_prob = 0.02 if criticality == "High" else 0.01 if criticality == "Medium" else 0.005
            month = date.month
            seasonal_factor = 1.5 if month in (3, 4, 5) else 1.0
            prob = min(0.5, base_prob * seasonal_factor + random.uniform(0, 0.03))
            used = 0
            if random.random() < prob:
                if unit_cost > 1000:
                    used = random.choices([0, 1, 2], weights=[0.7, 0.25, 0.05])[0]
                else:
                    used = random.choices([0, 1, 2, 3], weights=[0.5, 0.3, 0.15, 0.05])[0]
            rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "site_id": plant,
                "sku": sku,
                "quantity_used": used,
                "unit_cost": float(unit_cost),
                "lead_time_days": int(lead_time),
                "criticality": criticality,
                "failure_type": failure
            })
    date += timedelta(days=1)

sampled = random.sample(rows, 200)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(sampled[0].keys()))
    writer.writeheader()
    for r in sampled:
        writer.writerow(r)

print(f"Wrote {len(sampled)} rows to {OUT_CSV}")
print("First 20 rows preview:")
with open(OUT_CSV) as f:
    for i, line in enumerate(f):
        if i < 21:
            print(line.strip())
        else:
            break
