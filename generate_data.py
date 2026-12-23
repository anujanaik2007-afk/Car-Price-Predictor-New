"""Creates a realistic *synthetic* used-car dataset at data/cars.csv.

This lets the project run out of the box. When you are ready, replace
data/cars.csv with a real dataset from Kaggle (see README.md) and re-run
train_model.py.
"""
import os
from datetime import date

import numpy as np
import pandas as pd

CURRENT_YEAR = date.today().year
rng = np.random.default_rng(42)

# brand -> typical new-car price (in whole currency units, ~INR)
BRANDS = {
    "Maruti": 650_000, "Hyundai": 850_000, "Tata": 900_000, "Honda": 1_100_000,
    "Toyota": 1_500_000, "Mahindra": 1_300_000, "Ford": 1_000_000,
    "Volkswagen": 1_200_000, "BMW": 5_000_000, "Audi": 5_500_000,
    "Mercedes": 6_000_000,
}
LUXURY = {"BMW", "Audi", "Mercedes"}


def make_rows(n=6000):
    rows = []
    names = list(BRANDS)
    for _ in range(n):
        brand = rng.choice(names)
        year = int(rng.integers(2008, CURRENT_YEAR + 1))
        age = CURRENT_YEAR - year
        km = int(max(500, age * rng.uniform(7_000, 16_000) + rng.normal(0, 4_000)))
        if brand in LUXURY:
            fuel = rng.choice(["Petrol", "Diesel"], p=[0.45, 0.55])
        else:
            fuel = rng.choice(["Petrol", "Diesel", "CNG", "Electric"], p=[0.55, 0.30, 0.10, 0.05])
        transmission = rng.choice(["Manual", "Automatic"], p=[0.75, 0.25] if brand not in LUXURY else [0.05, 0.95])
        owner = int(rng.choice([1, 2, 3, 4], p=[0.62, 0.25, 0.09, 0.04]))

        price = BRANDS[brand]
        price *= np.exp(-0.115 * age)                  # yearly depreciation
        price *= np.exp(-km / 260_000)                 # wear and tear
        price *= {"Petrol": 1.0, "Diesel": 1.10, "CNG": 0.86, "Electric": 1.30}[fuel]
        price *= 1.12 if transmission == "Automatic" else 1.0
        price *= 0.93 ** (owner - 1)
        price *= rng.lognormal(0, 0.08)                # market noise
        rows.append((brand, year, km, fuel, transmission, owner, int(max(price, 25_000))))
    return pd.DataFrame(rows, columns=["brand", "year", "km_driven", "fuel", "transmission", "owner", "price"])


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = make_rows()
    df.to_csv("data/cars.csv", index=False)
    print(f"Wrote data/cars.csv with {len(df)} rows")
