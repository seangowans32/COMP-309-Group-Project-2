from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data"
RESULTS = ROOT / "results"
TARGET = "hotspot_next_month"
RANDOM_STATE = 42
K = 9  # ranking methods keep their top 9, so they compare fairly with the 9-feature set


def rank_features():
    # Step 1: Load train and validation only. The test file is not opened here.
    train = pd.read_csv(PROC / "train.csv")
    val = pd.read_csv(PROC / "validation.csv")
    from build_features import ALL_FEATURES
    numeric = ALL_FEATURES

    # Step 2: Check that validation starts after training, and that no feature or label is missing.
    assert train["forecast_month"].max() < val["forecast_month"].min()
    assert train[TARGET].notna().all() and val[TARGET].notna().all()
    assert not train[numeric].isna().any().any()
    assert not val[numeric].isna().any().any()

    # Step 3: Rank the 18 features by mutual information, using the training rows only.
    selector = SelectKBest(score_func=lambda X, y: mutual_info_classif(
        X, y, random_state=42
    ), k=10).fit(train[numeric], train[TARGET])
    mi = selector.scores_

    # Step 4: Rank the same features by how often a random forest uses them. Training rows only.
    importance_model = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=35,
        random_state=42, n_jobs=2
    )
    importance_model.fit(train[numeric], train[TARGET])
    rankings = pd.DataFrame({
        "feature": numeric,
        "mutual_information": mi,
        "random_forest_importance": importance_model.feature_importances_,
    })
    rankings["mi_rank"] = rankings["mutual_information"].rank(
        ascending=False, method="min"
    ).astype(int)
    rankings["forest_rank"] = rankings["random_forest_importance"].rank(
        ascending=False, method="min"
    ).astype(int)
    rankings = rankings.sort_values(["mi_rank","feature"])

    # Print the two original judges. The vote and the set-size test come next.
    print("\n--- TRAINING-ONLY FEATURE SELECTION ---")
    print(rankings.to_string(index=False))
    return rankings


def compare_methods(rankings):
    from build_features import ALL_FEATURES

    # Step 5: Load train and validation only. Sort by month so the CV folds run in time order.
    train = pd.read_csv(PROC / "train.csv").sort_values(["forecast_month", "HOOD_158"])
    val = pd.read_csv(PROC / "validation.csv")
    assert train["forecast_month"].max() < val["forecast_month"].min()
    X, y = train[ALL_FEATURES], train[TARGET]
    X_scaled = StandardScaler().fit_transform(X)
    cv = TimeSeriesSplit(n_splits=5)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)

    def top_k(score_series, k=K):
        return set(score_series.sort_values(ascending=False).head(k).index)

    scores = {}   # method -> one score per feature, higher means more useful
    kept = {}     # method -> the set of features that method keeps

    # Step 6: Reuse the two methods rank_features() already ran.
    ranked = rankings.set_index("feature").reindex(ALL_FEATURES)
    scores["mutual_info"] = ranked["mutual_information"]
    scores["random_forest"] = ranked["random_forest_importance"]
    kept["mutual_info"] = top_k(scores["mutual_info"])
    kept["random_forest"] = top_k(scores["random_forest"])

    # Step 7: ANOVA F-test (filter). Do the feature's values differ between hotspots and non-hotspots?
    f_values = f_classif(X, y)[0]
    scores["anova_f"] = pd.Series(f_values, index=ALL_FEATURES)
    kept["anova_f"] = top_k(scores["anova_f"])

    # Step 8: L1 logistic regression (embedded). Weak features get a weight of exactly 0 and drop out.
    l1 = LogisticRegression(
        l1_ratio=1, solver="saga", C=0.05, max_iter=5000,
        class_weight="balanced", random_state=RANDOM_STATE,
    ).fit(X_scaled, y)
    scores["l1_logistic"] = pd.Series(np.abs(l1.coef_[0]), index=ALL_FEATURES)
    kept["l1_logistic"] = {f for f, weight in zip(ALL_FEATURES, l1.coef_[0]) if weight != 0}

    # Step 9: RFECV (wrapper). Drop the weakest feature, rescore, repeat, and keep the best size.
    rfe = RFECV(
        lr, step=1, cv=cv, scoring="roc_auc", min_features_to_select=1, n_jobs=1
    ).fit(X_scaled, y)
    kept["rfecv_logistic"] = {f for f, keep in zip(ALL_FEATURES, rfe.support_) if keep}
    print(f"\nRFECV kept {rfe.n_features_} features (best CV ROC AUC "
          f"{rfe.cv_results_['mean_test_score'].max():.4f})")

    # Step 10: Vote table. 1 means that method kept the feature. Ranking methods keep their top 9.
    votes = pd.DataFrame(
        {m: [int(f in kept[m]) for f in ALL_FEATURES] for m in kept}, index=ALL_FEATURES
    )
    votes["votes"] = votes.sum(axis=1)
    # Tie-break: average rank across the four methods that score every feature (1 = best).
    votes["mean_rank"] = pd.DataFrame(scores).rank(ascending=False).mean(axis=1).round(2)
    votes = votes.sort_values(["votes", "mean_rank"], ascending=[False, True])
    print(f"\n--- WHICH METHOD KEPT WHICH FEATURE (1 = kept; ranking methods keep their top {K}) ---")
    print(votes.to_string())

    # Step 11: Try the top 1 feature, top 2, top 3 ... top 18 from the vote table.
    # Training-month cross-validation shows the score; validation months confirm it.
    # F1 uses the best cutoff on validation, as in evaluate_models.py.
    def tuned_f1(y_true, proba):
        return max(f1_score(y_true, proba >= t) for t in np.linspace(0.05, 0.95, 91))

    order = list(votes.index)
    curve_rows = []
    for k in range(1, len(order) + 1):
        cols = order[:k]
        cv_auc = []
        for fit_idx, test_idx in cv.split(X):
            m = make_pipeline(StandardScaler(), lr).fit(X.iloc[fit_idx][cols], y.iloc[fit_idx])
            cv_auc.append(roc_auc_score(y.iloc[test_idx], m.predict_proba(X.iloc[test_idx][cols])[:, 1]))
        model = make_pipeline(StandardScaler(), lr).fit(train[cols], train[TARGET])
        proba = model.predict_proba(val[cols])[:, 1]
        curve_rows.append({
            "k": k, "added_feature": cols[-1],
            "train_cv_auc": round(float(np.mean(cv_auc)), 4),
            "validation_auc": round(float(roc_auc_score(val[TARGET], proba)), 4),
            "validation_f1": round(float(tuned_f1(val[TARGET], proba)), 4),
        })
    curve = pd.DataFrame(curve_rows)
    print("\n--- HOW MANY FEATURES ARE NEEDED? (logistic regression) ---")
    print(curve.to_string(index=False))

    # One file for both tables. Row k of the curve is the k-th feature of the vote table, so they line up.
    # The score columns (k to validation_f1) are for a model that uses this feature and every row above it.
    combined = votes.rename_axis("feature").reset_index()
    combined = pd.concat([combined, curve.drop(columns="added_feature")], axis=1)
    RESULTS.mkdir(exist_ok=True)
    combined.to_csv(RESULTS / "feature_selection_results.csv", index=False)
    print("\nWrote feature_selection_results.csv to results/")

    # Hand the top 3 and top 5 by vote to compare(), so they are tested in both models.
    return {"vote_top3": order[:3], "vote_top5": order[:5]}


def compare(rankings, extra_sets=None):
    from build_features import ALL_FEATURES
    numeric = ALL_FEATURES
    train = pd.read_csv(PROC / "train.csv")
    val = pd.read_csv(PROC / "validation.csv")

    # Step 12: The five sets I compare. Counts plus ranks is the set I recommend.
    count_cols = ["last1", "mean3", "mean12", "same_month_ly", "trend"]
    relative_cols = [
        "last1_pct_rank", "mean3_pct_rank", "mean12_pct_rank", "same_month_ly_pct_rank"
    ]
    sets = {
        "counts_only": count_cols,
        "counts_plus_relative": count_cols + relative_cols,
        "all_features": numeric,
        "mutual_information_top10": rankings.nsmallest(10, "mi_rank")["feature"].tolist(),
        "forest_importance_top10": rankings.nsmallest(10, "forest_rank")["feature"].tolist(),
    }
    # The sets chosen by the vote (training data only) get the same test as the hand-picked sets.
    sets.update(extra_sets or {})
    runs = []
    for group_name, columns in sets.items():
        for model_name, clf in [
            ("Logistic Regression", LogisticRegression(max_iter=2000, random_state=42)),
            ("Decision Tree", DecisionTreeClassifier(
                max_depth=7, min_samples_leaf=55, random_state=42
            )),
        ]:
            # Step 13: Scale the numbers and one-hot the neighbourhood id. Both are fit on training only.
            preprocess = ColumnTransformer([
                ("numeric", StandardScaler(), columns),
                ("neighbourhood", OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                ), ["HOOD_158"]),
            ])
            fitted = Pipeline([
                ("preprocessor", preprocess), ("classifier", clf),
            ])
            input_columns = columns + ["HOOD_158"]
            fitted.fit(train[input_columns], train[TARGET])
            # Step 14: Score the validation months at a cutoff of 0.5. These are feature checks, not the final model.
            proba = fitted.predict_proba(val[input_columns])[:, 1]
            pred = (proba >= 0.5).astype(int)
            runs.append({
                "feature_set": group_name, "model": model_name,
                "number_of_numeric_features": len(columns),
                "validation_f1": float(f1_score(val[TARGET], pred)),
                "validation_auc": float(roc_auc_score(val[TARGET], proba)),
                "features": ", ".join(columns),
            })
    result = pd.DataFrame(runs).sort_values(["feature_set", "model"])
    # Step 15: Print the validation F1 and ROC AUC for each set.
    print("\n--- CHRONOLOGICAL VALIDATION FEATURE-SET COMPARISON ---")
    print(result.drop(columns=["features"]).round(4).to_string(index=False))
    return result


def compare_start_years():
    # Step 16: Compare training from 2015 with training from 2018, on the same validation years.
    from build_features import ALL_FEATURES
    train = pd.read_csv(PROC / "train.csv")
    val = pd.read_csv(PROC / "validation.csv")
    cols = ALL_FEATURES + ["HOOD_158"]
    results = []
    for first_year in (2015, 2018):
        period = train.loc[train["forecast_month"] >= f"{first_year}-01"].copy()
        # Step 17: Balance the training sample only. Validation keeps its real mix of hotspots.
        n = period[TARGET].value_counts().min()
        balanced = period.groupby(TARGET, group_keys=False).sample(n=n, random_state=42)
        model = Pipeline([
            ("preprocessor", ColumnTransformer([
                ("numeric", StandardScaler(), ALL_FEATURES),
                ("neighbourhood", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["HOOD_158"]),
            ])),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ])
        model.fit(balanced[cols], balanced[TARGET])
        scores = model.predict_proba(val[cols])[:, 1]
        predictions = (scores >= 0.5).astype(int)
        results.append({
            "start_year": first_year,
            "training_rows": len(period),
            "validation_f1": round(float(f1_score(val[TARGET], predictions)), 4),
            "validation_auc": round(float(roc_auc_score(val[TARGET], scores)), 4),
        })
    print("\n--- TRAINING FROM 2015 VS 2018 ---")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    rankings = rank_features()                    # Steps 1-4: the two original judges
    best_sets = compare_methods(rankings)         # Steps 5-11: five judges vote, then how many features
    compare(rankings, extra_sets=best_sets)       # Steps 12-15: test the feature sets in both models
    compare_start_years()                         # Steps 16-17: extra check on how much history to use
