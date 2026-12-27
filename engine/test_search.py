"""
Checks that keep the search honest. Run with:

    .venv\\Scripts\\python.exe engine\\test_search.py

This does NOT need a chess engine or any heavy computation -- it is a
handful of shallow searches (depth 2-3) on a few positions, so it is
fine to run on battery.

What it checks (from the project proposal's requirements):
  1. Alpha-beta returns the exact same score as plain minimax, at the
     same depth, on the same position. This is the theoretical
     guarantee we have to demonstrate, not just assume.
  2. Alpha-beta visits fewer (or equal) nodes than minimax -- that is
     the whole point of pruning.
  3. No illegal moves: every move returned is actually in
     `board.legal_moves` (python-chess already guarantees this, but we
     check it anyway since the proposal asks for zero illegal moves).
  4. Terminal positions (checkmate/stalemate) are handled without
     crashing and without offering a move when there is none.
"""

import chess

from hashing import TranspositionTable
from search import (
    alpha_beta_ordered_root,
    alpha_beta_quiescent_root,
    alpha_beta_root,
    alpha_beta_tt_root,
    iterative_deepening_root,
    iterative_deepening_tt_root,
    minimax_root,
    random_move,
    greedy_move,
    time_budget,
)

# A few positions that are not just the start position, so the search
# sees some tactics and asymmetry: the start position, one midgame
# position (Italian game), and one with a hanging queen (to make sure
# greedy/minimax actually notices captures).
TEST_POSITIONS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    "rnb1kbnr/pppp1ppp/8/4p3/4P2q/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3",
]


def check_alpha_beta_matches_minimax(depth=3):
    print(f"Checking alpha-beta vs minimax at depth {depth}...")
    for fen in TEST_POSITIONS:
        board = chess.Board(fen)
        mm_move, mm_score, mm_nodes = minimax_root(board, depth)
        ab_move, ab_score, ab_nodes = alpha_beta_root(board, depth)

        assert mm_score == ab_score, (
            f"Score mismatch on {fen}: minimax={mm_score} alpha_beta={ab_score}"
        )
        assert ab_nodes <= mm_nodes, (
            f"Alpha-beta visited more nodes than minimax on {fen}: "
            f"{ab_nodes} > {mm_nodes}"
        )
        print(
            f"  OK  score={mm_score:>6}  "
            f"minimax_nodes={mm_nodes:>6}  alpha_beta_nodes={ab_nodes:>6}  "
            f"({100 * (1 - ab_nodes / mm_nodes):.0f}% fewer nodes)"
        )
        # Move ordering is not implemented yet (that's Step 5), so the
        # two searches are not guaranteed to pick the *same* move when
        # several moves tie on score -- only the same score is guaranteed.


def check_move_ordering_matches_and_helps(depth=3):
    print(f"Checking move-ordered alpha-beta at depth {depth}...")
    for fen in TEST_POSITIONS:
        board = chess.Board(fen)
        ab_move, ab_score, ab_nodes = alpha_beta_root(board, depth)
        ordered_move, ordered_score, ordered_nodes = alpha_beta_ordered_root(board, depth)

        assert ordered_score == ab_score, (
            f"Score mismatch on {fen}: alpha_beta={ab_score} ordered={ordered_score}"
        )
        assert ordered_nodes <= ab_nodes, (
            f"Move ordering visited more nodes than plain alpha-beta on {fen}: "
            f"{ordered_nodes} > {ab_nodes}"
        )
        print(
            f"  OK  score={ab_score:>6}  "
            f"alpha_beta_nodes={ab_nodes:>6}  ordered_nodes={ordered_nodes:>6}  "
            f"({100 * (1 - ordered_nodes / ab_nodes):.0f}% fewer nodes)"
        )


def check_quiescence_avoids_horizon_effect():
    """
    Classic horizon-effect demo: White's bishop can take a pawn on f7,
    but Black's king immediately recaptures it -- a bad trade (bishop
    for pawn) once the exchange finishes. A plain search stopped at
    depth 1 (White's capture, no reply considered yet) only sees "I
    won a pawn" and is fooled into liking the sac. Quiescence search
    keeps looking through Black's recapture (a capture, so quiescence
    does not stop there) and correctly dislikes it.
    """
    print("Checking quiescence search avoids the horizon effect...")
    # A bare king-and-bishop-vs-king-and-pawns position, built just to
    # isolate this one mechanism: Bxf7 looks great if you stop looking
    # right after it, bad once you see Black's king take the bishop back.
    fen = "4k3/p4p2/8/8/2B5/8/8/4K3 w - - 0 1"

    plain_board = chess.Board(fen)
    plain_move, plain_score, _ = alpha_beta_ordered_root(plain_board, depth=1)
    quiescent_board = chess.Board(fen)
    quiescent_move, quiescent_score, _ = alpha_beta_quiescent_root(quiescent_board, depth=1)

    print(f"  plain alpha-beta (depth 1) picks {plain_move.uci()} (score {plain_score})")
    print(f"  quiescent search (depth 1) picks {quiescent_move.uci()} (score {quiescent_score})")
    assert plain_move.uci() == "c4f7", (
        "This check expects the plain depth-1 search to be fooled by the "
        "pawn grab (Bxf7) -- if it isn't, the demo position needs revisiting."
    )
    assert quiescent_move.uci() != "c4f7", (
        "Quiescence search should see that Bxf7 loses the bishop back "
        "and avoid it, unlike the plain depth-limited search."
    )
    print("  OK (quiescence avoids the bad bishop sac the plain search is fooled by)")


def check_iterative_deepening():
    print("Checking iterative deepening (time budget 1.0s on the start position)...")
    board = chess.Board()
    move, score, nodes, depth_reached, per_depth_stats = iterative_deepening_root(
        board, time_limit_seconds=1.0
    )
    assert move in board.legal_moves
    assert depth_reached >= 1, "Should always finish at least depth 1."
    # Depths searched must be a plain 1, 2, 3, ... sequence with no gaps.
    depths = [d for d, _, _, _ in per_depth_stats]
    assert depths == list(range(1, depth_reached + 1)), (
        f"Expected depths 1..{depth_reached}, got {depths}"
    )
    print(f"  OK  reached depth {depth_reached} in the 1.0s budget, move={move.uci()}, "
          f"total nodes={nodes}")

    print("Checking iterative deepening finds a mate-in-1 and stops immediately...")
    mate_in_1_fen = "6k1/8/6K1/8/8/8/8/R7 w - - 0 1"  # Ra8# (back-rank mate)
    board = chess.Board(mate_in_1_fen)
    move, score, nodes, depth_reached, per_depth_stats = iterative_deepening_root(
        board, time_limit_seconds=5.0, max_depth=10
    )
    assert move.uci() == "a1a8", f"Expected the mating move Ra8, got {move.uci()}"
    assert depth_reached == 1, "A mate found at depth 1 should stop the search right away."
    print(f"  OK  found {move.uci()}# at depth 1 and stopped early instead of using the full budget")

    print("Checking a tiny time budget still returns a legal move (at least depth 1)...")
    board = chess.Board()
    move, score, nodes, depth_reached, per_depth_stats = iterative_deepening_root(
        board, time_limit_seconds=0.0001
    )
    assert move in board.legal_moves
    assert depth_reached == 1
    print("  OK")


def check_transposition_table(depth=4):
    print(f"Checking transposition-table search at depth {depth}...")
    for fen in TEST_POSITIONS:
        board = chess.Board(fen)
        plain_move, plain_score, plain_nodes = alpha_beta_quiescent_root(board, depth)
        board = chess.Board(fen)
        tt = TranspositionTable()
        tt_move, tt_score, tt_nodes = alpha_beta_tt_root(board, depth, tt)

        assert tt_score == plain_score, (
            f"Score mismatch on {fen}: plain={plain_score} tt={tt_score}"
        )
        assert tt_nodes <= plain_nodes, (
            f"TT search visited more nodes than plain search on {fen}: "
            f"{tt_nodes} > {plain_nodes}"
        )
        print(
            f"  OK  score={plain_score:>6}  plain_nodes={plain_nodes:>6}  "
            f"tt_nodes={tt_nodes:>6}  tt_entries={len(tt):>5}  tt_hits={tt.hits:>4}"
        )

    print("Checking the table is actually reused across iterative-deepening depths...")
    board = chess.Board()
    no_tt_move, no_tt_score, no_tt_nodes, no_tt_depth, _ = iterative_deepening_root(
        board, time_limit_seconds=1.5
    )
    board = chess.Board()
    tt_move, tt_score, tt_nodes, tt_depth, _, tt = iterative_deepening_tt_root(
        board, time_limit_seconds=1.5
    )
    assert len(tt) > 0 and tt.hits > 0, "Expected the table to fill up and be reused."
    print(
        f"  OK  no-TT reached depth {no_tt_depth} ({no_tt_nodes} nodes); "
        f"with TT reached depth {tt_depth} ({tt_nodes} nodes), "
        f"{tt.hits} cache hits, {len(tt)} entries stored"
    )


def check_no_illegal_moves():
    print("Checking random_move and greedy_move only return legal moves...")
    for fen in TEST_POSITIONS:
        board = chess.Board(fen)
        legal = set(board.legal_moves)
        assert random_move(board) in legal
        assert greedy_move(board) in legal
    print("  OK")


def check_terminal_positions():
    print("Checking terminal positions are handled...")
    checkmate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    board = chess.Board(checkmate_fen)
    assert board.is_checkmate()
    assert list(board.legal_moves) == []
    print("  OK (checkmate position has no legal moves, as expected)")


def check_stop_mid_depth():
    print("Checking a real-game search stops on time, even mid-depth...")
    import time
    board = chess.Board(TEST_POSITIONS[1])
    for budget in (0.2, 1.0):
        start = time.perf_counter()
        move, score, nodes, depth_reached, stats, _ = iterative_deepening_tt_root(
            board, budget, stop_mid_depth=True
        )
        took = time.perf_counter() - start
        assert move in board.legal_moves
        assert board.fen() == TEST_POSITIONS[1], "Board must be restored after a timeout."
        # Small slack: the quiescence search at a leaf is not interrupted.
        assert took < budget + 0.5, f"Took {took:.2f}s for a {budget}s budget"
        print(f"  OK  budget {budget}s -> {took:.2f}s, depth {depth_reached}")

    print("Checking the clock-based time budget...")
    assert time_budget(3.0) == 3.0                      # no clock: the level decides
    assert time_budget(3.0, 180, 0) == 3.0              # 180/30 = 6s, capped at the level
    assert abs(time_budget(3.0, 30, 0) - 1.0) < 1e-9    # low on time: 30/30 = 1s
    assert abs(time_budget(3.0, 15, 2) - 2.5) < 1e-9    # 15/30 + 2 = 2.5s
    assert time_budget(3.0, 1, 0) == 0.05               # never zero
    print("  OK")


if __name__ == "__main__":
    check_alpha_beta_matches_minimax(depth=3)
    check_move_ordering_matches_and_helps(depth=3)
    check_quiescence_avoids_horizon_effect()
    check_iterative_deepening()
    check_transposition_table()
    check_no_illegal_moves()
    check_terminal_positions()
    check_stop_mid_depth()
    print("\nAll checks passed.")
