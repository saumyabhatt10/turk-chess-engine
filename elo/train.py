"""
Step 3 of the Elo predictor: train and compare regression models.

Models, from simplest to strongest:
  - Baseline: always predict the average training rating
  - Linear regression
  - Ridge regression
  - Random forest        (XGBoost, trained on the GPU)
  - Gradient boosting    (XGBoost, trained on the GPU)

Each model is trained once on all time controls together (the time
control is a feature), and once per speed (bullet / blitz / rapid),
because lichess keeps a separate rating for each speed.

Both rows of a game (White and Black) always land in the same split,
so the test set never contains half of a game the model trained on.

Input:  data/features.csv.gz   (from features.py)
Output: models/*.joblib, results/model_scores.csv,
        results/error_by_rating_band.csv
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "features.csv.gz"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

TEST_FRACTION = 0.2
RANDOM_SEED = 42

# XGBoost trains on the NVIDIA GPU. Use "cpu" on a machine without one.
DEVICE = "cuda"

SPEEDS = {
    "60+0": "bullet",
    "180+0": "blitz",
    "180+2": "blitz",
    "300+0": "blitz",
    "600+0": "rapid",
}

CATEGORICAL_FEATURES = ["time_control", "eco_group"]

# Each feature measures something different. features.py computes a few
# more, but these were dropped because they duplicate a feature below
# (correlation > 0.75 or an exact relationship), which made the linear
# model's coefficients impossible to read:
#   plies          = 2 x moves (correlation 1.0)
#   acpl           = average of the three phase ACPLs below
#   accuracy       = a transform of the same centipawn losses (r = 0.88 with acpl)
#   median_cpl     r = 0.74 with near_best_rate
#   opp_accuracy, opp_blunder_rate, opp_mistake_rate   duplicate opp_acpl
#   base_time, increment   fully determined by the time_control category
NUMERIC_FEATURES = [
    "is_white", "score", "lost_on_time", "won_on_time", "moves",
    "acpl_opening", "acpl_middlegame", "acpl_endgame", "near_best_rate",
    "inaccuracy_rate", "mistake_rate", "blunder_rate",
    "capture_rate", "check_rate", "castled_move",
    "time_per_move", "time_per_move_std", "time_first10",
    "time_trouble_rate", "clock_left_end",
    "opp_acpl",
]

TARGET = "elo"

# ============================================================
# Data
# ============================================================


def load_data(limit=None):
    data = pd.read_csv(INPUT_FILE, nrows=limit)
    # "B90" -> "B9": the ECO letter plus the first digit groups
    # openings into 50 families, enough detail without overfitting.
    data["eco_group"] = data["eco"].fillna("?").str[:2]
    data["speed"] = data["time_control"].map(SPEEDS)
    return data


def split_by_game(data):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_FRACTION, random_state=RANDOM_SEED
    )
    train_index, test_index = next(splitter.split(data, groups=data["game_id"]))
    return data.iloc[train_index], data.iloc[test_index]


# ============================================================
# Models
# ============================================================


def make_preprocessor(scale):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("categorical",
         OneHotEncoder(handle_unknown="ignore", min_frequency=20),
         CATEGORICAL_FEATURES),
    ])


def make_models():
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "linear": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("model", LinearRegression()),
        ]),
        "ridge": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "random_forest": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            # A random forest in XGBoost = ONE boosting round that grows
            # 300 independent trees in parallel, each on a random 80% of
            # rows and 50% of features per split, averaged together.
            ("model", xgb.XGBRegressor(
                n_estimators=1, num_parallel_tree=300, learning_rate=1.0,
                max_depth=12, min_child_weight=20,
                subsample=0.8, colsample_bynode=0.5,
                tree_method="hist", device=DEVICE, random_state=RANDOM_SEED,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("model", xgb.XGBRegressor(
                n_estimators=800, learning_rate=0.05, max_depth=8,
                min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=1.0,
                tree_method="hist", device=DEVICE, random_state=RANDOM_SEED,
            )),
        ]),
    }


# ============================================================
# Evaluation
# ============================================================


def scores(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def error_by_band(y_true, y_pred, band_width=200):
    bands = (np.asarray(y_true) // band_width) * band_width
    errors = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    table = pd.DataFrame({"rating_band": bands, "abs_error": errors})
    return table.groupby("rating_band")["abs_error"].agg(["mean", "count"])


def train_and_score(name, model, train, test, group):
    start = time.time()
    model.fit(train, train[TARGET])
    predictions = model.predict(test)
    seconds = time.time() - start

    result = {"group": group, "model": name, "train_rows": len(train),
              "test_rows": len(test), "seconds": round(seconds, 1)}
    result.update(scores(test[TARGET], predictions))
    print(f"  {group:<7} {name:<18} MAE {result['MAE']:6.1f}  "
          f"RMSE {result['RMSE']:6.1f}  R2 {result['R2']:.3f}  "
          f"({seconds:.0f}s)", flush=True)
    return result, predictions


def main(limit=None):
    # Hide XGBoost's note that test data is copied from CPU to GPU.
    xgb.set_config(verbosity=0)

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    data = load_data(limit)
    train, test = split_by_game(data)
    print(f"Train rows: {len(train):,}  Test rows: {len(test):,}")

    all_results = []
    band_tables = []

    # Groups: everything together, then one per speed.
    groups = [("all", train, test)]
    for speed in ["bullet", "blitz", "rapid"]:
        groups.append((speed, train[train.speed == speed], test[test.speed == speed]))

    for group, group_train, group_test in groups:
        print(f"\n== {group} ==")
        for name, model in make_models().items():
            result, predictions = train_and_score(
                name, model, group_train, group_test, group
            )
            all_results.append(result)

            bands = error_by_band(group_test[TARGET], predictions)
            bands["group"] = group
            bands["model"] = name
            band_tables.append(bands.reset_index())

            if name == "gradient_boosting":
                joblib.dump(model, MODEL_DIR / f"elo_{group}_{name}.joblib")

    pd.DataFrame(all_results).to_csv(RESULTS_DIR / "model_scores.csv", index=False)
    pd.concat(band_tables).to_csv(
        RESULTS_DIR / "error_by_rating_band.csv", index=False
    )
    print(f"\nSaved scores to {RESULTS_DIR} and models to {MODEL_DIR}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
