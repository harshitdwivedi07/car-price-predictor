# Valuate — Car Price Prediction App

A used-car price prediction model with a Flask web interface, ready to deploy on Render.

**Trained on real data**: CarDekho used-car listings (6,717 cleaned rows).
**Model accuracy: 91.5% test R², 87.2% 5-fold cross-validated R²** — the
CV score is the more honest estimate and sits right in the 85–90% target range.

## What's inside

```
car-price-predictor/
├── app.py                     # Flask app (serves UI + /predict API)
├── templates/index.html       # Web interface
├── model/
│   ├── train_model.py         # Training script
│   ├── car_price_model.pkl    # Trained sklearn pipeline (pre-trained, included)
│   └── metrics.json           # Saved accuracy metrics, shown in the UI
├── data/
│   ├── cardekho_raw.csv       # Original real dataset (CarDekho, via Kaggle)
│   ├── prepare_real_data.py   # Cleans cardekho_raw.csv -> car_data.csv
│   ├── car_data.csv           # Cleaned dataset actually used for training
│   └── generate_data.py       # (legacy) synthetic data generator, no longer used
├── requirements.txt
├── render.yaml                 # Render Blueprint (auto-config)
├── Procfile                    # Fallback start command
```

## About the data

`data/cardekho_raw.csv` is the real CarDekho used-car listings dataset
(the same one commonly used for the Kaggle "Vehicle dataset" / "Car
Price Prediction" exercises). `data/prepare_real_data.py` cleans it:

- Drops ~1,200 duplicate listings
- Extracts `brand` from the free-text car name (handles multi-word
  brands like "Land Rover", "Ashok Leyland")
- Cleans `max_power` into a numeric `horsepower` column
- Drops ~200 rows missing engine/power/mileage/seats data
- Maps owner text ("First Owner", "Second Owner", ...) to a 1–4 scale
- Converts price from raw INR to lakhs (1L = ₹100,000) for readability

Re-run the cleaning step any time with:
```bash
python data/prepare_real_data.py
```

## How the model works

- **Algorithm**: `RandomForestRegressor` (scikit-learn) inside a `Pipeline` with
  `ColumnTransformer` for preprocessing (one-hot encoding for categoricals,
  standard scaling for numerics).
- **Features**: brand, year/age, km driven, fuel type, transmission, owner count,
  seller type, engine cc, horsepower, mileage, seats.
- **Target**: `selling_price_lakhs`.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```
Visit `http://localhost:5000`.

## Deploy to Render

### Option A — Blueprint (easiest)
1. Push this folder to a new GitHub repo.
2. In Render: **New → Blueprint**, connect the repo. Render reads `render.yaml`
   and configures everything automatically.
3. Click **Apply** / **Deploy**.

### Option B — Manual Web Service
1. Push this folder to GitHub.
2. In Render: **New → Web Service**, connect the repo.
3. Set:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT`
4. Deploy. Render assigns a public URL automatically.

The trained model (`.pkl`) is already committed in the repo, so Render
doesn't need to retrain anything at deploy time — it just loads the pickle
and serves predictions.

## Retraining / improving accuracy

Run `python model/train_model.py` any time after changing `data/car_data.csv`
or the feature/model config. It prints test R², 5-fold CV R², MAE, and RMSE,
and re-saves the model + metrics used by the UI. Things you can tune in
`train_model.py`:
- `n_estimators`, `max_depth`, `min_samples_leaf` on `RandomForestRegressor`
- Add/remove features in `CATEGORICAL` / `NUMERIC`
- Try `GradientBoostingRegressor` or `HistGradientBoostingRegressor` for comparison
