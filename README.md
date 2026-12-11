# Auto Theft Hotspot Forecast

COMP309 Group Project #2, Group 4, Section 401.

A machine learning service that forecasts whether a Toronto neighbourhood will be a **hotspot** for auto theft next month. A neighbourhood is a hotspot if its theft count next month is at or above the 75th percentile of all 158 Toronto neighbourhoods for that month (ties included). The model is served through a Flask API with a web front end.

**Data:** Toronto Police Service Public Safety Data Portal, Community Safety Indicators (CSI), Auto Theft. Reports from January 2014 to 30 September 2026.

**Team:** Fatima Dabbous and Sean Gowans.

## Final model

Logistic regression (scikit-learn), all 18 features, `C = 1`, balanced class weights, decision threshold 0.53. It is trained on forecast months February 2015 to December 2021 only.

| Test months (Jan 2024 to Sep 2026) | F1 | Recall | ROC AUC |
|---|---|---|---|
| Logistic regression (deployed) | 0.6785 | 0.7817 | 0.8647 |
| Persistence baseline ("same as last month") | 0.6001 | 0.5985 | 0.7184 |

## Quick start

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python src/app.py
```

The API runs at http://127.0.0.1:5000. The front end opens at http://127.0.0.1:5000/ once the server is running.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Checks that the API is running |
| GET | `/neighbourhoods` | Returns the 158 neighbourhoods |
| GET | `/months` | Returns the 141 forecast months |
| POST | `/predict` | Returns the hotspot prediction for one neighbourhood and month |

`/months` has 141 entries: 140 months (February 2015 to September 2026) have known outcomes, plus October 2026, which is the live forecast month with no outcome yet.

Example request:

```json
{ "neighbourhood": "West Humber-Clairville (1)", "forecast_month": "2025-06" }
```

Example response:

```json
{
  "neighbourhood": "West Humber-Clairville (1)",
  "forecast_month": "2025-06",
  "predicted_hotspot": true,
  "hotspot_probability": 1.0,
  "threshold": 0.53,
  "recent_theft_count": 40,
  "explanation": "Predicted to be a hotspot relative to other Toronto neighbourhoods."
}
```

Errors: a missing or malformed body returns 400, and an unknown neighbourhood or month returns 404. The hotspot probability is the model's score for hotspot status. It is not the probability that a particular vehicle is stolen.

A Postman collection with all four endpoints and two error cases is in `postman/`. Import it and run it while the server is running.

## Project structure

```
data/         raw file (auto_theft.csv), cleaned data, neighbourhood-by-month panel,
              train / validation / test splits, features_lookup.csv, 16 exploration charts
src/          scripts, the Flask API (app.py) and the data exploration notebook
models/       hotspot_model.pkl (trained pipeline, saved with pickle), hotspot_model.json (features, threshold)
results/      feature selection and model evaluation results
figures/      confusion matrix, ROC curves, architecture diagram, API test screenshots
postman/      Postman collection
frontend/     index.html, the dashboard served at / (map, time slider, neighbourhood detail)
```

## Reproducing the pipeline

Run from the project root, in this order:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/prepare_data.py` | Cleans the raw events and builds the neighbourhood-by-month panel (`cleaned.csv`, `panel.csv`) |
| 2 | `python src/build_features.py` | Builds the 18 features and the time-ordered train / validation / test files |
| 3 | `python src/select_features.py` | Compares feature selection methods and feature sets (`results/`) |
| 4 | `python src/evaluate_models.py` | Trains and tunes the models, scores the test set, saves the deployed model |
| 5 | `python src/tune_and_balance.py` | Grid search for the best settings and a comparison of class balancing strategies (`results/tuning_results.csv`, `results/balancing_results.csv`). Uses train and validation only and does not change the deployed model |

Set `FLASK_DEBUG=1` before `python src/app.py` to run the API in Flask debug mode.

The map in `frontend/index.html` is already built in. `python src/make_map_data.py` regenerates it from the raw theft coordinates. The areas are approximate (the part of the city closest to the middle of each neighbourhood's thefts), not the official boundaries.

The data exploration (data dictionary, missing data, statistics, charts) is in `src/AutoTheft_DataExploration_Group4.ipynb`.

## Key assumptions and limits

- Events with an unknown neighbourhood (NSA) or an occurrence date before 2014 are dropped. Duplicate rows are removed by event ID.
- Months with no thefts are kept as zero.
- The split is by forecast month, so the model never learns from the future.
- 2026 is a partial year (to 30 September), and late reports can revise recent months.
- Predictions are estimates from historical patterns, not guarantees.
