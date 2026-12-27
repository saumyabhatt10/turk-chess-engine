"""
Measures Turk's search for the report and the website's "How Turk
works" page, and saves it to results/engine_benchmark.json:

  1. Nodes searched per depth by each search (minimax -> alpha-beta ->
     move ordering -> quiescence -> transposition table) on the same
     positions as test_search.py. Shows the exponential blow-up and how
     much each step cuts it.
  2. How deep iterative deepening gets in each Turk level's time
     budget (0.1s / 0.5s / 1.5s / 3s), with the mid-depth time stop.

Run with:
    .venv\\Scripts\\python.exe engine\\benchmark.py

Takes a few minutes (plain minimax at depth 4 is the slow part -- that
is the point it makes).
"""

import json
import time
from pathlib import Path

import chess

from hashing import TranspositionTable
from search import (
    alpha_beta_ordered_root,
    alpha_beta_quiescent_root,
    alpha_beta_root,
    alpha_beta_tt_root,
    iterative_deepening_tt_root,
    minimax_root,
)

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "engine_benchmark.json"

POSITIONS = {
    "Start position": chess.STARTING_FEN,
    "Midgame (Italian)": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "Hanging queen": "rnb1kbnr/pppp1ppp/8/4p3/4P2q/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3",
}

# (name, function, deepest depth worth waiting for)
SEARCHES = [
    ("Minimax", minimax_root, 4),
    ("Alpha-beta", alpha_beta_root, 5),
    ("+ Move ordering", alpha_beta_ordered_root, 5),
    ("+ Quiescence", alpha_beta_quiescent_root, 5),
    ("+ Transposition table", lambda board, depth: alpha_beta_tt_root(board, depth, TranspositionTable()), 5),
]

LEVEL_BUDGETS = [0.1, 0.5, 1.5, 3.0]

# Stop going deeper once one search takes longer than this (seconds).
SLOW = 120


def run(function, board, depth):
    start = time.perf_counter()
    move, score, nodes = function(board.copy(), depth)
    seconds = time.perf_counter() - start
    return {
        "depth": depth,
        "move": board.san(move) if move else None,
        "score": score,
        "nodes": nodes,
        "seconds": round(seconds, 3),
    }


def main():
    results = {"nodes_by_depth": {}, "levels": {}}

    for position_name, fen in POSITIONS.items():
        board = chess.Board(fen)
        results["nodes_by_depth"][position_name] = {}
        for search_name, function, max_depth in SEARCHES:
            rows = []
            for depth in range(1, max_depth + 1):
                row = run(function, board, depth)
                rows.append(row)
                print(f"{position_name:<18} {search_name:<22} depth {depth}: "
                      f"{row['nodes']:>9,} nodes  {row['seconds']:7.2f}s  {row['move']}", flush=True)
                if row["seconds"] > SLOW:
                    break
            results["nodes_by_depth"][position_name][search_name] = rows

    for position_name, fen in POSITIONS.items():
        rows = []
        for budget in LEVEL_BUDGETS:
            board = chess.Board(fen)
            start = time.perf_counter()
            move, score, nodes, depth, stats, _ = iterative_deepening_tt_root(
                board, budget, stop_mid_depth=True
            )
            rows.append({
                "budget": budget,
                "depth": depth,
                "nodes": nodes,
                "seconds": round(time.perf_counter() - start, 3),
                "move": board.san(move),
                "per_depth": [
                    {"depth": d, "score": s, "nodes": n, "seconds": round(t, 3)}
                    for d, s, n, t in stats
                ],
            })
            print(f"{position_name:<18} budget {budget}s: depth {depth}, {nodes:,} nodes", flush=True)
        results["levels"][position_name] = rows

    results["measured_at"] = time.strftime("%Y-%m-%d %H:%M")
    OUTPUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
