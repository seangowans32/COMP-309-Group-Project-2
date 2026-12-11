"""Hyperparameter tuning and class balancing for the hotspot classifiers.

This script is separate from evaluate_models.py. It does not change the
deployed model, the saved results, or the figures. It only writes two new
files in results/.

Like the rest of the project it uses training and validation months only.
The test file is never opened.

Part 1, hyperparameter tuning.
    A hyperparameter is a setting we choose before training (for example how
    deep a decision tree may grow). GridSearchCV tries every combination in a
    grid. Each combination is scored with time-ordered cross-validation on
    the training months, and the best one is kept.

Part 2, class balancing.
    Only about 32% of training rows are hotspots, so a model can score well
    by leaning toward "not a hotspot". Balancing corrects that. Four
    strategies are compared on the validation months, using the tuned
    settings from Part 1:
        none          fit on the data as it is
        class_weight  give hotspot rows a larger weight in the loss
        undersample   drop random non-hotspot rows until the classes match
        oversample    repeat random hotspot rows until the classes match
    Resampling is applied to the training rows only. Validation keeps its
    real mix of hotspots.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from build_features import ALL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data"
RESULTS = ROOT / "results"
TARGET = "hotspot_next_month"
RANDOM_STATE = 42


def load_splits():
    # Step 1: Load train and validation only. Sort training by month so CV folds run in time order.
    train = pd.read_csv(PROC / "train.csv").sort_values(["forecast_month", "HOOD_158"]).reset_index(drop=True)
    val = pd.read_csv(PROC / "validation.csv")
    assert train["forecast_month"].max() < val["forecast_month"].min()
    assert not train[ALL_FEATURES].isna().any().any()
    assert not val[ALL_FEATURES].isna().any().any()
    return train, val


def make_pipeline(name: str, class_weight=None, **params) -> Pipeline:
    if name == "Logistic Regression":
        model = LogisticRegression(
            max_iter=2000, class_weight=class_weight, random_state=RANDOM_STATE, **params
        )
    else:
        model = DecisionTreeClassifier(
            class_weight=class_weight, random_state=RANDOM_STATE, **params
        )
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def best_threshold(y_true, proba) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tune(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Step 2: The grids. Every value is scored by cross-validation on the training months.
    grids = {
        "Logistic Regression": {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
        "Decision Tree": {
            "model__max_depth": [3, 4, 5, 7, 10, None],
            "model__min_samples_leaf": [10, 30, 50, 100],
            "model__criterion": ["gini", "entropy"],
        },
    }
    cv = TimeSeriesSplit(n_splits=5)
    X, y = train[ALL_FEATURES], train[TARGET]
    rows, best_params = [], {}

    for name, grid in grids.items():
        # Step 3: Search. class_weight is fixed at balanced here so the search tunes only the model settings.
        search = GridSearchCV(
            make_pipeline(name, class_weight="balanced"),
            grid, scoring="roc_auc", cv=cv, n_jobs=2, refit=True,
        ).fit(X, y)
        # Step 4: Check the winner on the validation months. These rows were not used to pick it.
        proba = search.predict_proba(val[ALL_FEATURES])[:, 1]
        threshold = best_threshold(val[TARGET], proba)
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        rows.append({
            "algorithm": name,
            "combinations_tried": len(search.cv_results_["params"]),
            "best_params": str(best_params[name]),
            "cv_auc": round(float(search.best_score_), 4),
            "validation_auc": round(float(roc_auc_score(val[TARGET], proba)), 4),
            "validation_f1_tuned_threshold": round(
                float(f1_score(val[TARGET], proba >= threshold)), 4
            ),
            "threshold": round(threshold, 2),
        })
        # Step 5: Show the whole search so the report can describe it.
        detail = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        print(f"\n--- GRID SEARCH: {name} (scored by time-ordered CV ROC AUC) ---")
        print(detail.sort_values("rank_test_score").head(8).round(4).to_string(index=False))

    return pd.DataFrame(rows), best_params


def balance(train: pd.DataFrame, val: pd.DataFrame, best_params: dict) -> pd.DataFrame:
    # Step 6: Build the four training sets. Resampling uses the training rows only.
    hot = train[train[TARGET] == 1]
    not_hot = train[train[TARGET] == 0]
    n_small = min(len(hot), len(not_hot))
    under = pd.concat([hot.sample(n=n_small, random_state=RANDOM_STATE),
                       not_hot.sample(n=n_small, random_state=RANDOM_STATE)])
    n_large = max(len(hot), len(not_hot))
    over = pd.concat([not_hot,
                      hot.sample(n=n_large, replace=True, random_state=RANDOM_STATE)])
    strategies = {
        "none": (train, None),
        "class_weight": (train, "balanced"),
        "undersample": (under, None),
        "oversample": (over, None),
    }
    print(f"\nTraining rows: {len(train)} ({len(hot)} hotspots, {len(not_hot)} not). "
          f"Undersampled: {len(under)}. Oversampled: {len(over)}.")

    rows = []
    for name, params in best_params.items():
        for label, (frame, weight) in strategies.items():
            # Step 7: Fit on that training set and score the untouched validation months.
            model = make_pipeline(name, class_weight=weight, **params).fit(frame[ALL_FEATURES], frame[TARGET])
            proba = model.predict_proba(val[ALL_FEATURES])[:, 1]
            at_half = (proba >= 0.5).astype(int)
            threshold = best_threshold(val[TARGET], proba)
            rows.append({
                "algorithm": name,
                "strategy": label,
                "training_rows": len(frame),
                "training_hotspot_share": round(float(frame[TARGET].mean()), 3),
                "accuracy": round(float(accuracy_score(val[TARGET], at_half)), 4),
                "precision": round(float(precision_score(val[TARGET], at_half, zero_division=0)), 4),
                "recall": round(float(recall_score(val[TARGET], at_half, zero_division=0)), 4),
                "f1_at_0.5": round(float(f1_score(val[TARGET], at_half, zero_division=0)), 4),
                "f1_tuned_threshold": round(float(f1_score(val[TARGET], proba >= threshold)), 4),
                "roc_auc": round(float(roc_auc_score(val[TARGET], proba)), 4),
            })
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    train, val = load_splits()

    tuned, best_params = tune(train, val)
    print("\n--- BEST SETTINGS PER ALGORITHM ---")
    print(tuned.to_string(index=False))
    tuned.to_csv(RESULTS / "tuning_results.csv", index=False)

    balanced = balance(train, val, best_params)
    print("\n--- BALANCING STRATEGIES (validation months, tuned settings) ---")
    print(balanced.to_string(index=False))
    balanced.to_csv(RESULTS / "balancing_results.csv", index=False)
    print("\nWrote tuning_results.csv and balancing_results.csv to results/")


if __name__ == "__main__":
    main()
