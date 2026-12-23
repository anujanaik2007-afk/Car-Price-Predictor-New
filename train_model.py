"""Trains the price model and saves it to model/.

Usage:  python train_model.py
Reads data/cars.csv (creates a synthetic one if it does not exist).
"""
import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CURRENT_YEAR = date.today().year
DATA_PATH = "data/cars.csv"
OWNER_MAP = {"First Owner": 1, "Second Owner": 2, "Third Owner": 3,
             "Fourth & Above Owner": 4, "Test Drive Car": 1}


def load_data():
    if not os.path.exists(DATA_PATH):
        import generate_data
        os.makedirs("data", exist_ok=True)
        generate_data.make_rows().to_csv(DATA_PATH, index=False)

    df = pd.read_csv(DATA_PATH)

    # Support the common Kaggle "CarDekho" format (name, year, selling_price, ...)
    if "name" in df.columns and "selling_price" in df.columns:
        df["brand"] = df["name"].str.split().str[0]
        df["price"] = df["selling_price"]
        df["owner"] = df["owner"].map(OWNER_MAP).fillna(4).astype(int)

    needed = ["brand", "year", "km_driven", "fuel", "transmission", "owner", "price"]
    df = df[needed].dropna()
    df = df[(df["price"] > 0) & (df["km_driven"] >= 0) & (df["year"] <= CURRENT_YEAR)]
    df["age"] = CURRENT_YEAR - df["year"]
    return df


def main():
    df = load_data()
    features = ["brand", "age", "km_driven", "fuel", "transmission", "owner"]
    X, y = df[features], np.log1p(df["price"])  # log price = more stable errors
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          ["brand", "fuel", "transmission"])],
        remainder="passthrough",
    )

    # Baseline first, so you can see how much the better model helps
    base = Pipeline([("prep", prep), ("rf", LinearRegression())]).fit(X_train, np.expm1(y_train))
    base_r2 = r2_score(np.expm1(y_test), base.predict(X_test))

    model = Pipeline([("prep", prep),
                      ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                                   n_jobs=-1, random_state=1))])
    model.fit(X_train, y_train)

    pred = np.expm1(model.predict(X_test))
    actual = np.expm1(y_test)
    r2 = r2_score(actual, pred)
    mae = mean_absolute_error(actual, pred)
    mape = float(np.median(np.abs(pred - actual) / actual) * 100)

    print(f"Linear Regression R2: {base_r2:.3f}")
    print(f"Random Forest     R2: {r2:.3f} | MAE: {mae:,.0f} | typical error: {mape:.1f}%")

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/model.joblib", compress=3)
    meta = {
        "brands": sorted(df["brand"].unique().tolist()),
        "fuels": sorted(df["fuel"].unique().tolist()),
        "transmissions": sorted(df["transmission"].unique().tolist()),
        "year_min": int(df["year"].min()),
        "year_max": CURRENT_YEAR,
        "rows": int(len(df)),
        "r2": round(float(r2), 3),
        "typical_error_pct": round(mape, 1),
    }
    with open("model/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved model/model.joblib and model/meta.json")


if __name__ == "__main__":
    main()
