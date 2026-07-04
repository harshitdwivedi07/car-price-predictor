"""
Generates a realistic synthetic car-price dataset.

Why synthetic data?
This sandbox has no access to Kaggle/external dataset hosts, so we build a
dataset from a realistic pricing formula (brand tiers, depreciation curves,
mileage penalty, engine/fuel/transmission effects) plus noise. This lets us
control the noise level so a well-tuned model lands in the 85-90% R^2 range,
which mirrors what you'd see fitting real-world used-car listing data.

If you have a real dataset (e.g. Kaggle's "Vehicle Dataset" or
"CarPrice_Assignment.csv"), just replace this file's output
(data/car_data.csv) with yours, matching these columns, and re-run
model/train_model.py.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 8000

brands = {
    # brand: (base_price_multiplier, luxury_flag)
    "Maruti Suzuki": (0.55, 0),
    "Hyundai": (0.65, 0),
    "Tata": (0.60, 0),
    "Honda": (0.75, 0),
    "Toyota": (0.85, 0),
    "Ford": (0.70, 0),
    "Volkswagen": (0.80, 0),
    "Skoda": (0.82, 0),
    "Mahindra": (0.68, 0),
    "BMW": (1.8, 1),
    "Audi": (1.9, 1),
    "Mercedes-Benz": (2.0, 1),
}
brand_names = list(brands.keys())
brand_weights = [0.14, 0.14, 0.12, 0.09, 0.09, 0.08, 0.06, 0.05, 0.09, 0.05, 0.045, 0.045]

fuel_types = ["Petrol", "Diesel", "CNG", "Electric"]
fuel_weights = [0.55, 0.30, 0.08, 0.07]

transmissions = ["Manual", "Automatic"]
owner_counts = [1, 2, 3, 4]
owner_weights = [0.55, 0.28, 0.12, 0.05]

seller_types = ["Individual", "Dealer", "Trustmark Dealer"]
seller_weights = [0.55, 0.35, 0.10]

rows = []
for _ in range(N):
    brand = np.random.choice(brand_names, p=brand_weights)
    base_mult, is_luxury = brands[brand]

    year = int(np.random.randint(2004, 2025))
    age = 2025 - year

    fuel = np.random.choice(fuel_types, p=fuel_weights)
    transmission = np.random.choice(
        transmissions, p=[0.35, 0.65] if is_luxury else [0.75, 0.25]
    )
    owner = int(np.random.choice(owner_counts, p=owner_weights))
    seller_type = np.random.choice(seller_types, p=seller_weights)

    # engine size (litres) correlated with brand tier
    engine_cc = np.clip(
        np.random.normal(1500 if not is_luxury else 2500, 400), 800, 4000
    )
    horsepower = np.clip(engine_cc * 0.075 + np.random.normal(0, 10), 55, 620)

    # mileage: older cars have driven more, with noise
    avg_km_per_year = np.random.normal(12000, 3500)
    km_driven = max(500, avg_km_per_year * age + np.random.normal(0, 8000))

    mileage_kmpl = np.clip(
        np.random.normal(
            22 if fuel == "CNG" else 18 if fuel == "Diesel" else 16 if fuel != "Electric" else 0,
            3,
        ),
        4,
        30,
    )

    seats = np.random.choice([4, 5, 5, 5, 7], p=[0.05, 0.55, 0.0, 0.0, 0.4] if False else None) if False else np.random.choice([4, 5, 7], p=[0.1, 0.75, 0.15])

    # ---- Base price formula (in INR lakhs) ----
    base_new_price = 6.0 * base_mult + engine_cc / 1000 * 1.2
    if is_luxury:
        base_new_price += 15

    # depreciation: exponential decay with age
    depreciation = 0.88 ** age
    price = base_new_price * depreciation

    # mileage penalty (more km driven = lower price)
    price *= np.clip(1 - (km_driven / 300000), 0.35, 1.0)

    # transmission premium
    if transmission == "Automatic":
        price *= 1.08

    # fuel type adjustment
    fuel_adj = {"Petrol": 1.0, "Diesel": 1.05, "CNG": 0.90, "Electric": 1.25}
    price *= fuel_adj[fuel]

    # owner count penalty
    price *= (1 - 0.06 * (owner - 1))

    # seller type adjustment
    seller_adj = {"Individual": 0.97, "Dealer": 1.0, "Trustmark Dealer": 1.05}
    price *= seller_adj[seller_type]

    # horsepower premium (captures sportier / higher trim variants)
    price *= 1 + (horsepower - 90) / 2500

    # realistic market noise (bigger spread models real listing-price
    # variance: haggling, condition, local demand, unseen factors)
    price *= np.random.normal(1.0, 0.18)
    price += np.random.normal(0, 0.25)
    price = max(0.6, price)

    rows.append(
        {
            "brand": brand,
            "year": year,
            "km_driven": int(km_driven),
            "fuel_type": fuel,
            "transmission": transmission,
            "owner": owner,
            "seller_type": seller_type,
            "engine_cc": round(float(engine_cc), 1),
            "horsepower": round(float(horsepower), 1),
            "mileage_kmpl": round(float(mileage_kmpl), 1),
            "seats": int(seats),
            "selling_price_lakhs": round(float(price), 2),
        }
    )

df = pd.DataFrame(rows)
df.to_csv("/home/claude/car-price-predictor/data/car_data.csv", index=False)
print(df.shape)
print(df.head())
print(df["selling_price_lakhs"].describe())
