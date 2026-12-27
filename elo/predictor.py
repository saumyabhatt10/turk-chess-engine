"""
The trained Elo model, ready to use: load it once, then ask for both
players' ratings for a game (finished or still running).

Used by the pygame board (live_board.py, review.py) and by the website
server (server/app.py). Nothing here imports pygame, so the server can
use it on its own.
"""

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import features
import train


def speed_of(time_control):
    """
    Lichess's speed categories from the estimated game length
    (base + 40 x increment seconds). Works for any time control, so
    pasted games with other time controls still get a model.
    """
    base, increment = map(int, time_control.split("+"))
    estimated = base + 40 * increment
    if estimated < 180:
        return "bullet"
    if estimated < 480:
        return "blitz"
    return "rapid"


# Readable names for the model's inputs, used when explaining a
# prediction ("what pushed this rating up or down").
FEATURE_LABELS = {
    "is_white": "Playing White",
    "score": "Game result",
    "lost_on_time": "Lost on time",
    "won_on_time": "Won on time",
    "moves": "Game length",
    "acpl_opening": "Opening accuracy (ACPL)",
    "acpl_middlegame": "Middlegame accuracy (ACPL)",
    "acpl_endgame": "Endgame accuracy (ACPL)",
    "near_best_rate": "Share of near-best moves",
    "inaccuracy_rate": "Inaccuracies",
    "mistake_rate": "Mistakes",
    "blunder_rate": "Blunders",
    "capture_rate": "Captures",
    "check_rate": "Checks",
    "castled_move": "When castled",
    "time_per_move": "Time per move",
    "time_per_move_std": "Time-use consistency",
    "time_first10": "Time on first 10 moves",
    "time_trouble_rate": "Time trouble",
    "clock_left_end": "Clock left at the end",
    "opp_acpl": "Opponent's accuracy",
    "time_control": "Time control",
    "eco_group": "Opening family",
}


def _original_feature(encoded_name):
    """'numeric__acpl_opening' -> 'acpl_opening', 'categorical__time_control_180+0' -> 'time_control'."""
    kind, name = encoded_name.split("__", 1)
    if kind == "categorical":
        for categorical in train.CATEGORICAL_FEATURES:
            if name.startswith(categorical):
                return categorical
    return name


class EloModel:
    """Loads one gradient-boosting model per speed and predicts."""

    def __init__(self):
        xgb.set_config(verbosity=0)
        self.models = {}
        for speed in ("bullet", "blitz", "rapid"):
            model = joblib.load(
                train.MODEL_DIR / f"elo_{speed}_gradient_boosting.joblib"
            )
            # Two rows at a time: the CPU is plenty.
            model.named_steps["model"].set_params(device="cpu")
            self.models[speed] = model

    def _table(self, moves, time_control, result, termination, eco,
               start_eval, first_side):
        rows = features.player_rows(
            moves, time_control, result, termination, len(moves), eco,
            start_eval, first_side,
        )
        table = pd.DataFrame(rows)
        table["eco_group"] = (eco or "?")[:2]
        return rows, table

    def predict(self, moves, time_control, result, termination,
                eco="?", start_eval=20, first_side=0):
        """Returns (white_elo, black_elo, white_row, black_row)."""
        rows, table = self._table(moves, time_control, result, termination,
                                  eco, start_eval, first_side)
        white, black = self.models[speed_of(time_control)].predict(table)
        return round(float(white)), round(float(black)), rows[0], rows[1]

    def explain(self, moves, time_control, result, termination,
                eco="?", start_eval=20, first_side=0):
        """
        How much each input moved each player's estimate away from the
        model's average, in Elo points (XGBoost's built-in SHAP values:
        the contributions plus the average add up exactly to the
        prediction). Returns (average, [white_contributions, black_contributions]),
        each a {feature: points} dict.
        """
        _, table = self._table(moves, time_control, result, termination,
                               eco, start_eval, first_side)
        pipeline = self.models[speed_of(time_control)]
        prep = pipeline.named_steps["prep"]
        encoded = prep.transform(table)
        booster = pipeline.named_steps["model"].get_booster()
        contributions = booster.predict(
            xgb.DMatrix(np.asarray(encoded, dtype=float)), pred_contribs=True
        )
        names = [_original_feature(n) for n in prep.get_feature_names_out()]

        per_player = []
        for row in contributions:
            totals = {}
            for name, value in zip(names, row[:-1]):  # last column = average
                totals[name] = totals.get(name, 0.0) + float(value)
            per_player.append(totals)
        return float(contributions[0][-1]), per_player
