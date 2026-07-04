import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "car_price_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

app = Flask(__name__)

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH) as f:
    metrics = json.load(f)


def build_features(form):
    year = int(form["year"])
    row = {
        "brand": form["brand"],
        "fuel_type": form["fuel_type"],
        "transmission": form["transmission"],
        "seller_type": form["seller_type"],
        "year": year,
        "km_driven": float(form["km_driven"]),
        "owner": int(form["owner"]),
        "engine_cc": float(form["engine_cc"]),
        "horsepower": float(form["horsepower"]),
        "mileage_kmpl": float(form["mileage_kmpl"]),
        "seats": int(form["seats"]),
        "car_age": 2025 - year,
    }
    return pd.DataFrame([row])


@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() if request.is_json else request.form
        X = build_features(data)
        pred_lakhs = float(model.predict(X)[0])
        pred_lakhs = max(0.3, pred_lakhs)
        result = {
            "ok": True,
            "predicted_price_lakhs": round(pred_lakhs, 2),
            "predicted_price_inr": round(pred_lakhs * 100000),
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
