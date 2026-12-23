import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

# ---- Settings you may want to change -------------------------------------
CURRENCY = "₹"        # symbol shown before the price
LOCALE = "en-IN"      # number grouping, e.g. "en-US" -> 1,250,000
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CURRENT_YEAR = date.today().year

app = Flask(__name__)
model = joblib.load(os.path.join(BASE_DIR, "model", "model.joblib"))
with open(os.path.join(BASE_DIR, "model", "meta.json")) as f:
    meta = json.load(f)


@app.route("/")
def home():
    return render_template("index.html", meta=meta, currency=CURRENCY, locale=LOCALE)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    try:
        brand = str(data["brand"])
        year = int(data["year"])
        km = int(data["km_driven"])
        fuel = str(data["fuel"])
        transmission = str(data["transmission"])
        owner = int(data["owner"])
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Please fill in every field with valid values."), 400

    if brand not in meta["brands"]:
        return jsonify(error="Pick a brand from the list."), 400
    if not meta["year_min"] <= year <= meta["year_max"]:
        return jsonify(error=f"Year must be between {meta['year_min']} and {meta['year_max']}."), 400
    if not 0 <= km <= 500_000:
        return jsonify(error="Kilometres driven must be between 0 and 500,000."), 400
    if fuel not in meta["fuels"] or transmission not in meta["transmissions"]:
        return jsonify(error="Pick a fuel type and transmission."), 400
    if not 1 <= owner <= 4:
        return jsonify(error="Owner count must be between 1 and 4."), 400

    row = pd.DataFrame([{
        "brand": brand, "age": CURRENT_YEAR - year, "km_driven": km,
        "fuel": fuel, "transmission": transmission, "owner": owner,
    }])

    # Each tree in the forest gives its own guess. The spread of those guesses
    # tells us how unsure the model is, so we can show a range, not just one number.
    X = model.named_steps["prep"].transform(row)
    forest = model.named_steps["rf"]
    guesses = np.expm1([tree.predict(X)[0] for tree in forest.estimators_])
    estimate = float(np.expm1(forest.predict(X)[0]))
    low, high = np.percentile(guesses, [10, 90])

    return jsonify(
        estimate=round(estimate, -2),
        low=round(float(min(low, estimate)), -2),
        high=round(float(max(high, estimate)), -2),
    )


if __name__ == "__main__":
    app.run(debug=True)
