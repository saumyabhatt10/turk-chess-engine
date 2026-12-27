"""
Step 4 of the Elo predictor: understand the trained models.

1. Feature importance: which features the gradient-boosting model
   relies on most (XGBoost "gain": how much each feature reduced the
   error, summed over every split that used it).
2. Ridge coefficients: how many Elo points the linear model adds or
   subtracts when a feature goes up by one standard deviation. Easy to
   read: "+1 SD of accuracy -> +X Elo".
3. Learning curve: gradient boosting trained on 10k ... all training
   rows, always scored on the same test set. Shows whether more data
   would still help.

Run train.py first (this script loads the saved "all" model).

Output: results/feature_importance.csv, results/ridge_coefficients.csv,
        results/learning_curve.csv
"""

import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import train

LEARNING_CURVE_SIZES = [10_000, 30_000, 100_000, 300_000]


def original_feature(name):
    """'numeric__acpl' -> 'acpl', 'categorical__eco_group_B9' -> 'eco_group'."""
    kind, feature = name.split("__", 1)
    if kind == "categorical":
        for column in train.CATEGORICAL_FEATURES:
            if feature.startswith(column):
                return column
    return feature


# ============================================================
# 1. Feature importance
# ============================================================


def feature_importance():
    model = joblib.load(train.MODEL_DIR / "elo_all_gradient_boosting.joblib")
    names = model.named_steps["prep"].get_feature_names_out()
    booster = model.named_steps["model"].get_booster()

    # XGBoost names the columns f0, f1, ... in the order the
    # preprocessor produced them.
    gain = booster.get_score(importance_type="total_gain")
    table = pd.DataFrame({
        "feature": [original_feature(n) for n in names],
        "gain": [gain.get(f"f{i}", 0.0) for i in range(len(names))],
    })
    # One-hot columns (e.g. 50 opening families) are summed back
    # into the single feature they came from.
    table = table.groupby("feature", as_index=False)["gain"].sum()
    table["importance_%"] = 100 * table["gain"] / table["gain"].sum()
    table = table.sort_values("importance_%", ascending=False)

    print("\nFeature importance (gradient boosting, all time controls)")
    for row in table.itertuples():
        print(f"  {row.feature:<20} {row._3:5.1f}%")

    table[["feature", "importance_%"]].round(2).to_csv(
        train.RESULTS_DIR / "feature_importance.csv", index=False
    )


# ============================================================
# 2. Ridge coefficients
# ============================================================


def ridge_coefficients(train_rows):
    model = train.make_models()["ridge"]
    model.fit(train_rows, train_rows[train.TARGET])

    names = model.named_steps["prep"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_

    # Only the numeric features: they are standardised, so each
    # coefficient = Elo change for +1 standard deviation.
    table = pd.DataFrame({"feature": names, "elo_per_sd": coefficients})
    table = table[table["feature"].str.startswith("numeric__")].copy()
    table["feature"] = table["feature"].str.replace("numeric__", "")
    table = table.reindex(
        table["elo_per_sd"].abs().sort_values(ascending=False).index
    )

    print("\nRidge: Elo change for +1 standard deviation of each feature")
    for row in table.itertuples():
        print(f"  {row.feature:<20} {row.elo_per_sd:+7.1f}")

    table.round(1).to_csv(train.RESULTS_DIR / "ridge_coefficients.csv", index=False)


# ============================================================
# 3. Learning curve
# ============================================================


def learning_curve(train_rows, test_rows):
    games = np.array(train_rows["game_id"].unique(), dtype=object)
    rng = np.random.default_rng(train.RANDOM_SEED)
    rng.shuffle(games)

    sizes = [s for s in LEARNING_CURVE_SIZES if s < len(train_rows)]
    sizes.append(len(train_rows))

    print("\nLearning curve (gradient boosting, same test set every time)")
    results = []
    for size in sizes:
        # Take whole games (both players) until we have `size` rows.
        chosen = set(games[: size // 2])
        subset = train_rows[train_rows["game_id"].isin(chosen)]

        model = train.make_models()["gradient_boosting"]
        model.fit(subset, subset[train.TARGET])
        scores = train.scores(test_rows[train.TARGET], model.predict(test_rows))
        scores["train_rows"] = len(subset)
        results.append(scores)
        print(f"  {len(subset):>8,} rows   MAE {scores['MAE']:6.1f}   "
              f"R2 {scores['R2']:.3f}", flush=True)

    pd.DataFrame(results)[["train_rows", "MAE", "RMSE", "R2"]].round(3).to_csv(
        train.RESULTS_DIR / "learning_curve.csv", index=False
    )


def main(limit=None):
    xgb.set_config(verbosity=0)
    data = train.load_data(limit)
    train_rows, test_rows = train.split_by_game(data)

    feature_importance()
    ridge_coefficients(train_rows)
    learning_curve(train_rows, test_rows)
    print(f"\nSaved tables to {train.RESULTS_DIR}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
