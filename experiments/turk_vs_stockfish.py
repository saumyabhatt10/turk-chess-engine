"""
How accurate is Turk? Compares Turk with Stockfish on real positions.

Positions come from real lichess games (data/games_subset.csv.gz): one
random position from each of N games, between move 6 and move 40, so
openings, middlegames and early endgames are all represented.

For every position:
  1. Evaluation: Turk's evaluate() (no search) vs Stockfish's evaluation
     at depth 14, both in centipawns from White's view, capped at
     +-1000 like the rest of the project.
  2. Move choice: Turk searches for --turk-time seconds (default 0.5s,
     i.e. level 2) and Stockfish at depth 14. Do they pick the same move?
  3. Move quality: how many centipawns Turk's move gives away compared
     with Stockfish's best move (judged by Stockfish, depth 12 after
     each move) -- the same "centipawn loss" the Elo predictor uses.

    .venv\\Scripts\\python.exe experiments\\turk_vs_stockfish.py              (200 positions, ~3 min)
    .venv\\Scripts\\python.exe experiments\\turk_vs_stockfish.py --positions 1000 --turk-time 1.5

Saves results/turk_vs_stockfish.json (read by the "How Turk works" page).
"""

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import chess
import chess.engine
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "engine"))

import evaluation  # noqa: E402
import search as turk_search  # noqa: E402
from matches import STOCKFISH_PATH  # noqa: E402

EVAL_CAP = 1000
SAN_PATTERN = re.compile(r'\d+\.(?:\.\.)?\s+(\S+?)[?!]*\s+\{')


def cap(cp):
    return max(-EVAL_CAP, min(EVAL_CAP, cp))


def sample_positions(count, seed):
    games = pd.read_csv(PROJECT_DIR / "data" / "games_subset.csv.gz", usecols=["movetext"], nrows=count * 20)
    rng = random.Random(seed)
    rows = rng.sample(range(len(games)), count * 2)
    positions = []
    for row in rows:
        sans = SAN_PATTERN.findall(games.movetext.iloc[row])
        if len(sans) < 14:
            continue
        board = chess.Board()
        stop = rng.randint(10, min(80, len(sans) - 1))
        try:
            for san in sans[:stop]:
                board.push_san(san)
        except ValueError:
            continue
        if not board.is_game_over():
            positions.append(board)
        if len(positions) == count:
            break
    return positions


def stockfish_score(engine, board, depth):
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    return cap(info["score"].white().score(mate_score=100_000)), info.get("pv", [None])[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--turk-time", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    start = time.time()
    positions = sample_positions(args.positions, args.seed)
    sf = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    rows = []
    for i, board in enumerate(positions, start=1):
        sf_eval, sf_best = stockfish_score(sf, board, 14)
        turk_static = cap(evaluation.evaluate(board))
        turk_move, turk_score, _, depth, _, _ = turk_search.iterative_deepening_tt_root(
            board, args.turk_time, stop_mid_depth=True)
        sign = 1 if board.turn == chess.WHITE else -1

        def after(move):
            board.push(move)
            if board.is_checkmate():
                value = -EVAL_CAP if board.turn == chess.WHITE else EVAL_CAP
            elif board.is_game_over(claim_draw=True):
                value = 0
            else:
                value = stockfish_score(sf, board, 12)[0]
            board.pop()
            return value

        best_after = after(sf_best)
        turk_after = best_after if turk_move == sf_best else after(turk_move)
        rows.append({
            "fen": board.fen(),
            "stockfish_eval": sf_eval,
            "turk_eval": turk_static,
            "turk_search_eval": cap(turk_score),
            "same_move": turk_move == sf_best,
            "turk_move": board.san(turk_move),
            "stockfish_move": board.san(sf_best),
            "turk_depth": depth,
            "cp_loss": max(0, sign * (best_after - turk_after)),
        })
        if i % 25 == 0:
            print(f"{i}/{len(positions)} positions", flush=True)
    sf.quit()

    def correlation(xs, ys):
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        return cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))

    sf_evals = [r["stockfish_eval"] for r in rows]
    losses = sorted(r["cp_loss"] for r in rows)
    result = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M"),
        "positions": len(rows),
        "turk_time": args.turk_time,
        "eval_correlation": round(correlation([r["turk_eval"] for r in rows], sf_evals), 3),
        "search_eval_correlation": round(correlation([r["turk_search_eval"] for r in rows], sf_evals), 3),
        "same_move_rate": round(sum(r["same_move"] for r in rows) / len(rows), 3),
        "mean_cp_loss": round(sum(losses) / len(losses), 1),
        "median_cp_loss": losses[len(losses) // 2],
        "blunder_rate": round(sum(loss >= 200 for loss in losses) / len(losses), 3),
        "mean_turk_depth": round(sum(r["turk_depth"] for r in rows) / len(rows), 2),
        "minutes": round((time.time() - start) / 60, 1),
        "rows": rows,
    }
    out = PROJECT_DIR / "results" / "turk_vs_stockfish.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
