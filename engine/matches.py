"""
Step 9: measuring Turk's strength.

Everything earlier (evaluation.py, search.py, ordering.py, hashing.py)
builds the engine. This file plays it against things with a known
strength, so we can put real numbers in the report rather than just
"it seems to play okay":

  - win/draw/loss against the baselines and against itself at
    different levels, to show each step actually made the engine
    stronger, not just more complicated.
  - win/draw/loss against Stockfish set to a known, fixed rating
    (`UCI_LimitStrength`/`UCI_Elo`), which lets us say "Turk at level
    N plays at roughly Elo X" with real evidence behind it.
  - average centipawn loss (ACPL) of Turk's own moves, measured by a
    separate Stockfish analysis pass -- the exact same idea
    `elo/features.py` uses to judge a human's moves, applied to our
    own engine instead. `engine/` has no dependency on `elo/` (per
    ENGINE_PLAN.md), so this is a small, independent re-implementation
    rather than an import.
  - search efficiency: nodes per second, time per move.

Stockfish is used here only as a yardstick, exactly as the project
proposal specifies -- never as part of Turk's own move choice.
"""

import time
from pathlib import Path

import chess
import chess.engine

from hashing import TranspositionTable
from search import alpha_beta_quiescent_root, greedy_move, iterative_deepening_tt_root, random_move

PROJECT_DIR = Path(__file__).resolve().parent.parent
# Stockfish: the copy in the project's stockfish/ folder, or the older
# one in Documents\stockfish if that's where it is.
STOCKFISH_PATH = next(
    (path for path in (
        PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
        Path.home() / "Documents" / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
    ) if path.exists()),
    PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
)

# A long game that never finishes is almost always two weak players
# shuffling pieces with no plan; capping ply count keeps a match
# series from running forever on a handful of such games (it is
# counted as a draw, the same as any other unfinished game).
DEFAULT_MAX_PLIES = 150


# ============================================================
# Players
# ============================================================
# Every "player" below is a function `board -> (move, info)`, where
# `info` is a small dict of whatever stats that move is worth
# recording (nodes searched, depth reached, search time). This common
# shape is what lets `play_game` below treat every kind of opponent
# -- baseline, Turk at any level, or Stockfish -- identically.

def random_player(board):
    return random_move(board), {}


def greedy_player(board):
    return greedy_move(board), {}


def turk_depth_player(depth):
    """A Turk level defined by a fixed search depth (no clock)."""

    def player(board):
        move, score, nodes = alpha_beta_quiescent_root(board, depth)
        return move, {"score": score, "nodes": nodes, "depth": depth}

    return player


def turk_timed_player(seconds):
    """
    A Turk level defined by a per-move time budget (Step 7's
    iterative deepening). One transposition table is kept for the
    whole game, not just one move: many positions recur a few plies
    later in the same game, so the table built while thinking about
    one move keeps paying off on the next one too.
    """
    tt = TranspositionTable()

    def player(board):
        move, score, nodes, depth, _stats, _tt = iterative_deepening_tt_root(board, seconds, tt)
        return move, {"score": score, "nodes": nodes, "depth": depth}

    return player


def stockfish_player(engine, elo=None, think_time=0.1):
    """
    A player backed by a running Stockfish engine. With `elo` given,
    Stockfish's own strength-limiting is turned on (`UCI_LimitStrength`
    + `UCI_Elo`), which is what gives us an opponent of *known*
    strength to calibrate Turk's levels against. Stockfish only
    supports this down to about 1320 Elo; lower numbers are clamped
    to its own supported range by the engine itself.
    """
    if elo is not None:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
    else:
        engine.configure({"UCI_LimitStrength": False})

    def player(board):
        result = engine.play(board, chess.engine.Limit(time=think_time))
        return result.move, {}

    return player


# ============================================================
# Playing one game, and a series of games
# ============================================================

def play_game(white_player, black_player, max_plies=DEFAULT_MAX_PLIES):
    """Plays one game between two players (see above) and reports it."""
    board = chess.Board()
    moves = []
    node_counts = {"white": 0, "black": 0}
    move_seconds = {"white": [], "black": []}

    while not board.is_game_over(claim_draw=True) and len(moves) < max_plies:
        side = "white" if board.turn == chess.WHITE else "black"
        player = white_player if board.turn == chess.WHITE else black_player

        start = time.perf_counter()
        move, info = player(board)
        move_seconds[side].append(time.perf_counter() - start)

        # The project proposal asks for zero illegal moves; this is
        # the automated check that holds every player to that,
        # baselines, Turk and Stockfish alike.
        if move is None or move not in board.legal_moves:
            raise RuntimeError(f"{side} player returned an illegal move: {move}")

        node_counts[side] += info.get("nodes", 0)
        board.push(move)
        moves.append(move)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
    else:
        result = "1/2-1/2"  # ran out of plies without a decision: counted as a draw

    return {
        "result": result,
        "plies": len(moves),
        "moves": moves,
        "node_counts": node_counts,
        "move_seconds": move_seconds,
    }


def play_series(player_a, player_b, games, max_plies=DEFAULT_MAX_PLIES, verbose=True):
    """
    Plays `games` games between `player_a` and `player_b`, alternating
    who has White each game so neither side's move-order advantage
    skews the result. Returns win/draw/loss counts from `player_a`'s
    point of view, plus every individual game's detail.
    """
    wins = draws = losses = 0
    game_logs = []

    for i in range(games):
        a_is_white = i % 2 == 0
        if a_is_white:
            game = play_game(player_a, player_b, max_plies)
        else:
            game = play_game(player_b, player_a, max_plies)

        result = game["result"]
        if result == "1/2-1/2":
            draws += 1
            outcome = "draw"
        elif (result == "1-0") == a_is_white:
            wins += 1
            outcome = "win"
        else:
            losses += 1
            outcome = "loss"

        game_logs.append({**game, "a_is_white": a_is_white, "outcome": outcome})
        if verbose:
            colour = "White" if a_is_white else "Black"
            print(f"  game {i + 1}/{games}: player_a as {colour} -> {outcome} "
                  f"({result}, {game['plies']} plies)")

    return {"wins": wins, "draws": draws, "losses": losses, "games": game_logs}


# ============================================================
# Move quality: average centipawn loss (ACPL), measured independently
# ============================================================
# Same definition `elo/features.py` uses for a human's moves, applied
# here to one side's moves in a finished game. Re-implemented rather
# than imported, since `engine/` is meant to stand on its own (the
# pygame app is what ties `engine/` and `elo/` together, not the
# other way round).

def measure_acpl(moves, side, stockfish_path=STOCKFISH_PATH, depth=12):
    """
    Average centipawn loss for `side` across `moves` (a finished
    game's move list, from the start position), judged by a fresh
    Stockfish analysis at `depth`. Lower is better; a near-perfect
    player scores close to 0.
    """
    board = chess.Board()
    losses = []

    with chess.engine.SimpleEngine.popen_uci(str(stockfish_path)) as engine:
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        previous_cp = info["score"].white().score(mate_score=100_000)

        for move in moves:
            mover_is_target = board.turn == side
            board.push(move)
            info = engine.analyse(board, chess.engine.Limit(depth=depth))
            cp = info["score"].white().score(mate_score=100_000)

            if mover_is_target:
                # Switch both evaluations to the mover's own point of
                # view, then the loss is simply how much worse it got.
                before = previous_cp if side == chess.WHITE else -previous_cp
                after = cp if side == chess.WHITE else -cp
                losses.append(max(0, before - after))

            previous_cp = cp

    return sum(losses) / len(losses) if losses else 0.0


# ============================================================
# Search efficiency, summarised from a finished game or series
# ============================================================

def search_efficiency(game):
    """Nodes/second and seconds/move for each side of one played game."""
    stats = {}
    for side in ("white", "black"):
        nodes = game["node_counts"][side]
        seconds = sum(game["move_seconds"][side])
        move_count = len(game["move_seconds"][side])
        stats[side] = {
            "moves": move_count,
            "total_seconds": seconds,
            "nodes_per_second": nodes / seconds if seconds > 0 else 0,
            "seconds_per_move": seconds / move_count if move_count > 0 else 0,
        }
    return stats
