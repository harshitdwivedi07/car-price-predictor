"""
Trains a car price prediction model.

Pipeline:
  - One-hot encode categorical columns (brand, fuel_type, transmission, seller_type)
  - Scale numeric columns
  - RandomForestRegressor (tuned) inside an sklearn Pipeline
  - Saves the fitted pipeline to model/car_price_model.pkl

Target metric: R^2 score on a held-out test set, reported as "accuracy %".
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
DATA_PATH = os.path.join(_ROOT_DIR, "data", "car_data.csv")
MODEL_PATH = os.path.join(_THIS_DIR, "car_price_model.pkl")
METRICS_PATH = os.path.join(_THIS_DIR, "metrics.json")

CATEGORICAL = ["brand", "fuel_type", "transmission", "seller_type"]
NUMERIC = ["year", "km_driven", "owner", "engine_cc", "horsepower", "mileage_kmpl", "seats"]
TARGET = "selling_price_lakhs"

df = pd.read_csv(DATA_PATH)

# ---- simple feature engineering ----
df["car_age"] = 2025 - df["year"]
NUMERIC = NUMERIC + ["car_age"]

X = df[CATEGORICAL + NUMERIC]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=4,
    min_samples_split=8,
    max_features=0.6,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# cross-val for a more robust accuracy estimate
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")

print("=" * 50)
print(f"Test R^2 (accuracy): {r2 * 100:.2f}%")
print(f"5-fold CV R^2 mean:  {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
print(f"MAE:  {mae:.3f} lakhs")
print(f"RMSE: {rmse:.3f} lakhs")
print("=" * 50)

joblib.dump(pipeline, MODEL_PATH)

metrics = {
    "r2_test": round(r2 * 100, 2),
    "r2_cv_mean": round(cv_scores.mean() * 100, 2),
    "r2_cv_std": round(cv_scores.std() * 100, 2),
    "mae_lakhs": round(float(mae), 3),
    "rmse_lakhs": round(float(rmse), 3),
    "n_samples": len(df),
    "features": CATEGORICAL + NUMERIC,
    "brands": sorted(df["brand"].unique().tolist()),
    "fuel_types": sorted(df["fuel_type"].unique().tolist()),
    "transmissions": sorted(df["transmission"].unique().tolist()),
    "seller_types": sorted(df["seller_type"].unique().tolist()),
    "year_min": int(df["year"].min()),
    "year_max": int(df["year"].max()),
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"Model saved to {MODEL_PATH}")
print(f"Metrics saved to {METRICS_PATH}")
