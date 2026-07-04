"""
Cleans the real CarDekho used-car dataset (data/cardekho_raw.csv) into
data/car_data.csv, matching the column schema the training pipeline expects.

Source: CarDekho used-car listings dataset (Kaggle), provided by the user.
This REPLACES the earlier synthetic dataset with real listing data.

Cleaning steps:
  - Drop exact duplicate rows (repeated listings)
  - Extract brand from the free-text `name` column (handles multi-word
    brands like "Land Rover", "Ashok Leyland")
  - Clean `max_power` (string, some blank/whitespace entries) to numeric
  - Drop rows with missing engine/power/mileage/seats (~2.7% of rows)
  - Map `owner` text categories to a numeric scale (1-4), treating
    "Test Drive Car" as a 1st-owner/near-new car
  - Rename columns to the schema used by model/train_model.py and app.py
  - Convert selling_price (raw INR) to lakhs for consistency with the UI
"""

import numpy as np
import pandas as pd

import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(_THIS_DIR, "cardekho_raw.csv")
OUT_PATH = os.path.join(_THIS_DIR, "car_data.csv")

df = pd.read_csv(RAW_PATH)
print(f"Raw shape: {df.shape}")

# ---- drop duplicates ----
df = df.drop_duplicates().reset_index(drop=True)
print(f"After dropping duplicates: {df.shape}")

# ---- extract brand from name ----
MULTI_WORD_BRANDS = {"Land": "Land Rover", "Ashok": "Ashok Leyland"}


def extract_brand(name: str) -> str:
    first = name.split()[0]
    return MULTI_WORD_BRANDS.get(first, first)


df["brand"] = df["name"].apply(extract_brand)

# ---- clean max_power (has some blank/whitespace-only entries) ----
df["horsepower"] = pd.to_numeric(df["max_power"], errors="coerce")

# ---- rename columns to pipeline schema ----
df = df.rename(
    columns={
        "fuel": "fuel_type",
        "mileage(km/ltr/kg)": "mileage_kmpl",
        "engine": "engine_cc",
    }
)

# ---- drop rows with missing critical numeric fields ----
before = len(df)
df = df.dropna(subset=["engine_cc", "horsepower", "mileage_kmpl", "seats"])
print(f"Dropped {before - len(df)} rows with missing engine/power/mileage/seats")

# ---- drop rows with implausible zero values ----
df = df[(df["horsepower"] > 0) & (df["engine_cc"] > 0)]

# ---- map owner text to numeric scale ----
owner_map = {
    "Test Drive Car": 1,
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
}
df["owner"] = df["owner"].map(owner_map)

# ---- convert price to lakhs (1 lakh = 100,000 INR) ----
df["selling_price_lakhs"] = df["selling_price"] / 100000.0

# ---- final column selection, matching train_model.py's expectations ----
final_cols = [
    "brand",
    "year",
    "km_driven",
    "fuel_type",
    "transmission",
    "owner",
    "seller_type",
    "engine_cc",
    "horsepower",
    "mileage_kmpl",
    "seats",
    "selling_price_lakhs",
]
df = df[final_cols].reset_index(drop=True)
df["seats"] = df["seats"].astype(int)

print(f"Final cleaned shape: {df.shape}")
print(df.head())
print(df["selling_price_lakhs"].describe())

df.to_csv(OUT_PATH, index=False)
print(f"Saved cleaned dataset to {OUT_PATH}")
