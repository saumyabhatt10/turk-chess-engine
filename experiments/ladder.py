"""
Turk vs Stockfish ladder: how strong is Turk, measured in Elo?

Plays Turk (at one or more levels) against Stockfish limited to known
ratings (UCI_LimitStrength + UCI_Elo), alternating colours, then
estimates Turk's rating from the results. For every game it also asks
our own Elo predictor what it thinks of Turk's moves, so the two ways
of rating Turk can be compared.

    .venv\\Scripts\\python.exe experiments\\ladder.py
    .venv\\Scripts\\python.exe experiments\\ladder.py --levels 1 2 3 --elos 1320 1600 1900 2200 --games 6

The website's "Turk vs Stockfish" page starts this same script in the
background. Progress is written to a JSON file after every game
(default results/arena/ladder-<time>.json), so it can be watched and
stopped at any time.

How long it takes: a game is ~40 moves each. Turk thinks up to its
level's time per move (level 1: 0.1s, 2: 0.5s, 3: 1.5s, 4: 3s),
Stockfish --sf-time per move (default 0.1s), plus ~2s to analyse the
game afterwards. So roughly: level 1 ~10s a game, level 2 ~25s,
level 3 ~70s, level 4 ~2.5 min.

How the rating is estimated: Elo's own formula says a player rated R
scores E = 1 / (1 + 10^((R_opp - R)/400)) against an opponent rated
R_opp. We pick the R that makes the actual results most likely
(maximum likelihood, wins = 1, draws = 0.5, losses = 0) across all
opponents at once, and report a 95% interval (the range of R whose
likelihood is within 1.92 log-units of the best, the usual
likelihood-ratio rule).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "engine"))
sys.path.insert(0, str(PROJECT_DIR / "elo"))

import features  # noqa: E402
import predictor  # noqa: E402
import search as turk_search  # noqa: E402
from hashing import TranspositionTable  # noqa: E402
from matches import STOCKFISH_PATH  # noqa: E402

LEVEL_SECONDS = {1: 0.1, 2: 0.5, 3: 1.5, 4: 3.0}
MAX_PLIES = 200            # longer games are counted as draws
ANALYSIS_DEPTH = 10        # Stockfish depth for judging Turk's moves afterwards
# Ladder games have no clock, so the Elo predictor sees move quality
# only (clock features filled with typical values) under a blitz model.
PREDICTOR_TIME_CONTROL = "300+0"


# ============================================================
# Rating from results
# ============================================================

def expected(rating, opponent):
    return 1 / (1 + 10 ** ((opponent - rating) / 400))


def estimate_rating(results):
    """
    results: list of (opponent_rating, score). Returns
    (rating, low, high) by maximum likelihood, or None without games.
    low/high are None when the data can't bound them (e.g. Turk won
    every game: then it's "at least" the lower end).
    """
    if not results:
        return None
    grid = range(400, 3601, 5)

    def log_likelihood(r):
        total = 0.0
        for opponent, score in results:
            e = min(max(expected(r, opponent), 1e-9), 1 - 1e-9)
            total += score * math.log(e) + (1 - score) * math.log(1 - e)
        return total

    values = {r: log_likelihood(r) for r in grid}
    best = max(values, key=values.get)
    inside = [r for r in grid if values[r] >= values[best] - 1.92]
    low = min(inside) if min(inside) > grid.start else None
    high = max(inside) if max(inside) < grid[-1] else None
    return best, low, high


# ============================================================
# One game
# ============================================================

class Stopped(Exception):
    """The website asked to stop (it creates <out>.stop)."""


STOP_FILE = None


def check_stop():
    if STOP_FILE is not None and STOP_FILE.exists():
        raise Stopped()


def play_game(level, elo, turk_white, sf_engine, sf_time):
    board = chess.Board()
    tt = TranspositionTable()
    sf_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
    turk_info = []
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
        check_stop()
        if (board.turn == chess.WHITE) == turk_white:
            move, _, nodes, depth, _, _ = turk_search.iterative_deepening_tt_root(
                board, LEVEL_SECONDS[level], tt, stop_mid_depth=True)
            turk_info.append({"depth": depth, "nodes": nodes})
        else:
            move = sf_engine.play(board, chess.engine.Limit(time=sf_time)).move
        board.push(move)
    result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    return board, result, turk_info


def judge(board, result, turk_white, analyser, model):
    """Turk's ACPL and our Elo predictor's view of Turk's play."""
    replay = chess.Board()
    sans, evals = [], []
    for move in board.move_stack:
        sans.append(replay.san(move))
        replay.push(move)
        if replay.is_checkmate():
            cp = -features.EVAL_CAP if replay.turn == chess.WHITE else features.EVAL_CAP
        elif replay.is_game_over(claim_draw=True):
            cp = 0
        else:
            info = analyser.analyse(replay, chess.engine.Limit(depth=ANALYSIS_DEPTH))
            cp = info["score"].white().score(mate_score=100_000)
        evals.append(max(-features.EVAL_CAP, min(features.EVAL_CAP, cp)))
    moves = features.annotated_moves(sans, evals, [None] * len(sans))
    white, black, white_row, black_row = model.predict(
        moves, PREDICTOR_TIME_CONTROL, result, "Normal")
    turk_row = white_row if turk_white else black_row
    return {
        "turk_acpl": turk_row["acpl"],
        "turk_accuracy": turk_row["accuracy"],
        "predicted_turk": white if turk_white else black,
        "predicted_stockfish": black if turk_white else white,
    }


def pgn_of(board, white, black, result):
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Turk vs Stockfish ladder"
    game.headers["White"], game.headers["Black"] = white, black
    game.headers["Result"] = result
    return str(game)


# ============================================================
# Summary
# ============================================================

def summarise(games):
    by_level = {}
    for g in games:
        by_level.setdefault(g["level"], []).append(g)
    summary = {}
    for level, rows in sorted(by_level.items()):
        per_elo = {}
        for g in rows:
            t = per_elo.setdefault(g["stockfish_elo"], {"wins": 0, "draws": 0, "losses": 0})
            t["wins" if g["turk_score"] == 1 else "draws" if g["turk_score"] == 0.5 else "losses"] += 1
        for elo, t in per_elo.items():
            n = t["wins"] + t["draws"] + t["losses"]
            t["score"] = (t["wins"] + 0.5 * t["draws"]) / n
            t["games"] = n
        estimate = estimate_rating([(g["stockfish_elo"], g["turk_score"]) for g in rows])
        acpls = [g["turk_acpl"] for g in rows if g["turk_acpl"] == g["turk_acpl"]]
        predicted = [g["predicted_turk"] for g in rows]
        summary[str(level)] = {
            "games": len(rows),
            "per_elo": {str(k): v for k, v in sorted(per_elo.items())},
            "rating": estimate[0], "low": estimate[1], "high": estimate[2],
            "turk_acpl": round(sum(acpls) / len(acpls), 1) if acpls else None,
            "predicted_turk_mean": round(sum(predicted) / len(predicted)) if predicted else None,
        }
    return summary


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--elos", type=int, nargs="+", default=[1320, 1600, 1900, 2200])
    parser.add_argument("--games", type=int, default=6, help="games per (level, Stockfish Elo)")
    parser.add_argument("--sf-time", type=float, default=0.1, help="Stockfish seconds per move")
    parser.add_argument("--out", type=Path,
                        default=PROJECT_DIR / "results" / "arena" / f"ladder-{time.strftime('%Y%m%d-%H%M%S')}.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    global STOP_FILE
    STOP_FILE = args.out.with_suffix(".stop")

    state = {
        "status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {"levels": args.levels, "elos": args.elos, "games": args.games, "sf_time": args.sf_time},
        "total": len(args.levels) * len(args.elos) * args.games,
        "games": [], "summary": {},
    }

    def save():
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        temp.replace(args.out)

    save()
    model = predictor.EloModel()
    sf = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    analyser = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    try:
        for level in args.levels:
            for elo in args.elos:
                for i in range(args.games):
                    turk_white = i % 2 == 0
                    start = time.perf_counter()
                    board, result, turk_info = play_game(level, elo, turk_white, sf, args.sf_time)
                    turk_score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == turk_white)
                    turk_name, sf_name = f"Turk (level {level})", f"Stockfish {elo}"
                    game = {
                        "level": level, "stockfish_elo": elo, "turk_white": turk_white,
                        "result": result, "turk_score": turk_score, "plies": len(board.move_stack),
                        "turk_depth_mean": round(sum(t["depth"] for t in turk_info) / max(1, len(turk_info)), 2),
                        "seconds": round(time.perf_counter() - start, 1),
                        "pgn": pgn_of(board, turk_name if turk_white else sf_name,
                                      sf_name if turk_white else turk_name, result),
                    }
                    game.update(judge(board, result, turk_white, analyser, model))
                    state["games"].append(game)
                    state["summary"] = summarise(state["games"])
                    save()
                    print(f"level {level} vs SF {elo} game {i + 1}/{args.games}: {result} "
                          f"(Turk {'White' if turk_white else 'Black'}, {game['plies']} plies, "
                          f"{game['seconds']}s, predictor says Turk {game['predicted_turk']})", flush=True)
        state["status"] = "done"
    except (KeyboardInterrupt, Stopped):
        state["status"] = "stopped"
    finally:
        state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if state["status"] == "running":
            state["status"] = "stopped"
        save()
        sf.quit()
        analyser.quit()
    print(json.dumps(state["summary"], indent=1))


if __name__ == "__main__":
    main()
