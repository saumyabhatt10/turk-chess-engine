"""
Step 2 of the Elo predictor: turn each game into two training rows,
one for White and one for Black.

Every row describes how ONE player played in that game. The target is
that player's rating. The opponent's rating is never used as a feature,
because lichess pairs players of similar strength and it would leak the
answer. The opponent's *play* (their accuracy etc.) is fair to use: it
is visible in the game itself.

Input:  data/games_subset.csv.gz   (from prepare_data.py)
Output: data/features.csv.gz
"""

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "games_subset.csv.gz"
OUTPUT_FILE = PROJECT_DIR / "data" / "features.csv.gz"

# Evals are capped at +-10 pawns; a forced mate counts as the cap.
EVAL_CAP = 1000

# Game phases, measured in the player's own move number.
OPENING_MOVES = 10
MIDDLEGAME_MOVES = 30

# A move that loses less than this many centipawns counts as "best".
NEAR_BEST_CP = 10

# Remaining clock below this fraction of the base time = time trouble.
TIME_TROUBLE_FRACTION = 0.1

# One move: "12." or "12...", the SAN move (with optional ?!/??/! glyph)
# and the { ... } comment holding [%eval] and [%clk].
MOVE_PATTERN = re.compile(r'(\d+)\.(?:\.\.)?\s+(\S+)\s+\{([^}]*)\}')
EVAL_PATTERN = re.compile(r'\[%eval\s+(#?-?[\d.]+)\]')
CLOCK_PATTERN = re.compile(r'\[%clk\s+(\d+):(\d+):(\d+)\]')

# ============================================================
# Parsing helpers
# ============================================================


def eval_to_centipawns(text):
    """'0.35' -> 35, '#-3' -> -EVAL_CAP. Always from White's view."""
    if text.startswith("#"):
        return EVAL_CAP if not text.startswith("#-") else -EVAL_CAP
    return max(-EVAL_CAP, min(EVAL_CAP, round(float(text) * 100)))


def win_percent(cp):
    """Lichess's conversion from centipawns to White's win chance (0-100)."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def move_accuracy(win_before, win_after):
    """Lichess's per-move accuracy (0-100) from the mover's win chances."""
    drop = max(0.0, win_before - win_after)
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * drop) - 3.1669))


def annotation_glyph(win_before, win_after):
    """
    Lichess's move annotation from the mover's win chance (0-100):
    a drop of 15+ points is a blunder, 10+ a mistake, 5+ an inaccuracy.
    """
    drop = win_before - win_after
    if drop >= 15:
        return "??"
    if drop >= 10:
        return "?"
    if drop >= 5:
        return "?!"
    return ""


def annotated_moves(sans, evals, clocks, start_eval=20, first_side=0):
    """
    For games we analyse ourselves (live board, pasted games): add
    lichess-style annotation glyphs to the SAN moves, giving the same
    (san, eval, clock) format as parse_moves(). Stops at the first move
    whose eval is still missing.
    """
    moves = []
    previous = start_eval
    for i, (san, eval_cp, clock) in enumerate(zip(sans, evals, clocks)):
        if eval_cp is None:
            break
        sign = 1 if (i + first_side) % 2 == 0 else -1
        glyph = annotation_glyph(win_percent(sign * previous),
                                 win_percent(sign * eval_cp))
        moves.append((san + glyph, eval_cp, clock))
        previous = eval_cp
    return moves


def parse_moves(movetext):
    """List of (san, eval_cp or None, clock_seconds or None) per half-move."""
    moves = []
    for _, san, comment in MOVE_PATTERN.findall(movetext):
        eval_match = EVAL_PATTERN.search(comment)
        clock_match = CLOCK_PATTERN.search(comment)

        eval_cp = eval_to_centipawns(eval_match.group(1)) if eval_match else None
        clock = None
        if clock_match:
            h, m, s = map(int, clock_match.groups())
            clock = h * 3600 + m * 60 + s

        moves.append((san, eval_cp, clock))
    return moves


# ============================================================
# Per-player features
# ============================================================


def side_features(moves, side, base_time, increment, start_eval=20, first_side=0):
    """
    Features for one side. side = 0 for White, 1 for Black.
    Normal games start with White (first_side=0), so White makes the
    even half-moves. A game pasted from a FEN can start with Black.
    start_eval: eval of the position before the first move.
    """
    losses = []          # centipawns lost per move (>= 0)
    accuracies = []      # lichess accuracy per move
    phase_losses = {"opening": [], "middlegame": [], "endgame": []}
    time_spent = []      # seconds used per move
    clocks_left = []     # seconds on the clock after each move

    inaccuracies = mistakes = blunders = 0
    captures = checks = 0
    castled_move = 0     # own move number of castling, 0 = never

    # Eval before the first move (normal start position: ~ +0.20).
    previous_eval = start_eval
    previous_clock = {0: base_time, 1: base_time}
    own_move_number = 0

    for i, (san, eval_cp, clock) in enumerate(moves):
        mover = (i + first_side) % 2

        if mover == side:
            own_move_number += 1

            # ---- move quality (needs the eval after this move) ----
            if eval_cp is not None:
                # Convert both evals to the mover's point of view.
                sign = 1 if side == 0 else -1
                before = sign * previous_eval
                after = sign * eval_cp
                loss = max(0, before - after)
                losses.append(loss)
                accuracies.append(
                    move_accuracy(win_percent(before), win_percent(after))
                )

                if own_move_number <= OPENING_MOVES:
                    phase_losses["opening"].append(loss)
                elif own_move_number <= MIDDLEGAME_MOVES:
                    phase_losses["middlegame"].append(loss)
                else:
                    phase_losses["endgame"].append(loss)

            # ---- lichess annotation glyphs ----
            if san.endswith("??"):
                blunders += 1
            elif san.endswith("?!"):
                inaccuracies += 1
            elif san.endswith("?"):
                mistakes += 1

            # ---- move style ----
            if "x" in san:
                captures += 1
            if "+" in san or "#" in san:
                checks += 1
            if san.startswith("O-O") and castled_move == 0:
                castled_move = own_move_number

            # ---- clock ----
            if clock is not None:
                spent = previous_clock[side] - clock + increment
                time_spent.append(max(0, spent))
                clocks_left.append(clock)
                previous_clock[side] = clock

        if eval_cp is not None:
            previous_eval = eval_cp

    own_moves = own_move_number
    losses = np.array(losses, dtype=float)
    time_spent = np.array(time_spent, dtype=float)
    clocks_left = np.array(clocks_left, dtype=float)
    total_time = base_time + increment * own_moves

    def rate(count):
        # Share of own moves; undefined before the player has moved.
        return count / own_moves if own_moves else np.nan

    def mean_or_nan(values):
        return float(np.mean(values)) if len(values) else np.nan

    return {
        "moves": own_moves,
        # move quality
        "acpl": mean_or_nan(losses),
        "median_cpl": float(np.median(losses)) if len(losses) else np.nan,
        "accuracy": mean_or_nan(accuracies),
        "near_best_rate": mean_or_nan(losses < NEAR_BEST_CP),
        "acpl_opening": mean_or_nan(phase_losses["opening"]),
        "acpl_middlegame": mean_or_nan(phase_losses["middlegame"]),
        "acpl_endgame": mean_or_nan(phase_losses["endgame"]),
        "inaccuracy_rate": rate(inaccuracies),
        "mistake_rate": rate(mistakes),
        "blunder_rate": rate(blunders),
        # style
        "capture_rate": rate(captures),
        "check_rate": rate(checks),
        "castled_move": castled_move,
        # clock (as fractions of the time available, so time controls compare)
        "time_per_move": mean_or_nan(time_spent) / total_time if total_time else np.nan,
        "time_per_move_std": float(np.std(time_spent)) / total_time
        if len(time_spent) and total_time else np.nan,
        "time_first10": mean_or_nan(time_spent[:10]) / total_time
        if total_time else np.nan,
        "time_trouble_rate": mean_or_nan(clocks_left < TIME_TROUBLE_FRACTION * base_time),
        "clock_left_end": clocks_left[-1] / base_time
        if len(clocks_left) and base_time else np.nan,
    }


# ============================================================
# Per-game rows
# ============================================================

QUALITY_FEATURES = ["acpl", "accuracy", "blunder_rate", "mistake_rate"]


def player_rows(moves, time_control, result, termination, plies, eco,
                start_eval=20, first_side=0):
    """
    The two feature rows (White first, then Black) for a list of parsed
    moves. Used for the dataset AND by the live board, so a game played
    in the app is described exactly like the training games.
    result: "1-0", "0-1", "1/2-1/2", or None while the game is running.
    """
    base_time, increment = map(int, time_control.split("+"))

    white = side_features(moves, 0, base_time, increment, start_eval, first_side)
    black = side_features(moves, 1, base_time, increment, start_eval, first_side)

    rows = []
    for side, own, opponent in ((0, white, black), (1, black, white)):
        if result is None or result == "1/2-1/2":
            score = 0.5
        else:
            white_won = result == "1-0"
            score = 1.0 if white_won == (side == 0) else 0.0

        row = {
            "time_control": time_control,
            "base_time": base_time,
            "increment": increment,
            "is_white": 1 - side,
            "score": score,
            "lost_on_time": int(termination == "Time forfeit" and score == 0),
            "won_on_time": int(termination == "Time forfeit" and score == 1),
            "plies": plies,
            "eco": eco,
        }
        row.update(own)
        # How well the opponent played (NOT their rating).
        for name in QUALITY_FEATURES:
            row["opp_" + name] = opponent[name]
        rows.append(row)

    return rows


def game_rows(game):
    moves = parse_moves(game.movetext)
    rows = player_rows(moves, game.time_control, game.result,
                       game.termination, game.plies, game.eco)
    for side, row in enumerate(rows):
        row["game_id"] = game.game_id
        row["elo"] = game.white_elo if side == 0 else game.black_elo
    return rows


def build_features(limit=None):
    games = pd.read_csv(INPUT_FILE, nrows=limit)
    print(f"Loaded {len(games):,} games")

    rows = []
    for i, game in enumerate(games.itertuples(index=False), start=1):
        rows.extend(game_rows(game))
        if i % 50_000 == 0:
            print(f"  {i:,} games done", flush=True)

    features = pd.DataFrame(rows)
    features.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {len(features):,} rows x {features.shape[1]} columns "
          f"to {OUTPUT_FILE}")
    return features


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build_features(limit)
