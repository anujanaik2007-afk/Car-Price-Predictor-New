# Used Car Price Estimator

A Flask website that predicts a used car's resale price with a Random Forest model.

## Run it

```bash
pip install -r requirements.txt
python train_model.py      # trains the model (creates sample data if needed)
python app.py              # open http://127.0.0.1:5000
```

## Project layout

| File | What it does |
|------|--------------|
| `generate_data.py` | Makes a synthetic sample dataset so the project runs immediately |
| `train_model.py` | Cleans data, trains Linear Regression (baseline) and Random Forest, saves the model |
| `app.py` | Flask server: serves the page and the `/api/predict` endpoint |
| `templates/index.html` | The page |
| `static/style.css`, `static/app.js` | Styling and the form logic |

## Use real data (recommended)

1. Download a used-car dataset from Kaggle (search "CarDekho vehicle dataset").
2. Save it as `data/cars.csv`. The CarDekho format (`name`, `year`, `selling_price`, `km_driven`, `fuel`, `transmission`, `owner`) works as is.
3. Run `python train_model.py` again, then restart the app.

## Settings

At the top of `app.py`, change `CURRENCY` and `LOCALE` (for example `"$"` and `"en-US"`).

## Deploy for free

On Render: create a Web Service from your GitHub repo, build command `pip install -r requirements.txt && python train_model.py`, start command `gunicorn app:app`.

## Ideas to extend it

- Add a car model field (Swift, City, ...) as a feature
- Compare more models (Gradient Boosting, XGBoost) and show the scores
- Add a chart of price against age
- Save each estimate in a SQLite database
