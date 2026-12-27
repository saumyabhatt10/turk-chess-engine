"""
Step 1, 3, 4: the search algorithms, from simplest to strongest.

Every function here answers the same question -- "what is the best
move in this position, and how good is it?" -- using `evaluation.evaluate`
to judge positions. They are written in order of how much they build on
each other:

  random_move     -- the performance floor: any legal move.
  greedy_move      -- 1-ply lookahead: the best move after just this move.
  minimax          -- looks `depth` moves ahead for both sides, no pruning.
  alpha_beta       -- the same result as minimax, far fewer nodes visited.

Each search function also returns `nodes_visited`, the count of
positions it looked at, so we can compare them directly (this is the
"search efficiency" measurement from the project proposal).
"""

import random
import time

import chess

from evaluation import MATE_SCORE, evaluate
from hashing import EXACT, LOWER_BOUND, UPPER_BOUND, TranspositionTable, zobrist_hash
from ordering import KillerMoves, order_moves

INFINITY = 10 ** 9


# ============================================================
# Step 1: baselines
# ============================================================

def random_move(board, rng=None):
    """Picks uniformly among the legal moves. The weakest possible player."""
    rng = rng or random
    moves = list(board.legal_moves)
    return rng.choice(moves)


def greedy_move(board):
    """
    Tries every legal move and keeps the one that leaves the *mover*
    best off by material + position, one ply deep (no reply considered).
    """
    best_move = None
    best_score = -INFINITY
    mover_is_white = board.turn == chess.WHITE

    for move in board.legal_moves:
        board.push(move)
        score = evaluate(board)
        board.pop()
        # evaluate() is from White's point of view; flip it if Black
        # just moved, so "best_score" always means "best for the mover".
        score = score if mover_is_white else -score
        if score > best_score:
            best_score = score
            best_move = move

    return best_move


# ============================================================
# Step 3: plain minimax
# ============================================================
# Written in the textbook two-function form (one call per side) rather
# than the more compact "negamax" trick, so it reads the same way the
# algorithm is usually taught: White maximises its own score, Black
# minimises White's score.

def minimax(board, depth, maximizing, depth_from_root=0):
    """
    Returns (score, nodes_visited). `maximizing` is True when it is
    White's point of view to optimise for at this node (so it flips
    at every ply, following whoever is actually to move).
    """
    if depth == 0 or board.is_game_over():
        return evaluate(board, depth_from_root), 1

    nodes_visited = 1
    if maximizing:
        best_score = -INFINITY
        for move in board.legal_moves:
            board.push(move)
            score, child_nodes = minimax(board, depth - 1, False, depth_from_root + 1)
            board.pop()
            nodes_visited += child_nodes
            best_score = max(best_score, score)
        return best_score, nodes_visited
    else:
        best_score = INFINITY
        for move in board.legal_moves:
            board.push(move)
            score, child_nodes = minimax(board, depth - 1, True, depth_from_root + 1)
            board.pop()
            nodes_visited += child_nodes
            best_score = min(best_score, score)
        return best_score, nodes_visited


def minimax_root(board, depth):
    """
    Runs minimax from the root and also returns which move achieved the
    best score, since `minimax` itself only reports the score.
    """
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    nodes_visited = 1

    for move in board.legal_moves:
        board.push(move)
        score, child_nodes = minimax(board, depth - 1, not maximizing, 1)
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move

    return best_move, best_score, nodes_visited


# ============================================================
# Step 4: alpha-beta pruning
# ============================================================
# Same tree, same result as minimax (proven in METHODOLOGY for the
# FAI write-up: see engine/tests/test_alpha_beta_matches_minimax.py),
# but a branch is cut as soon as we know the other side would never
# let the game reach it. `alpha` is the best score the maximiser can
# already guarantee elsewhere; `beta` is the best the minimiser can
# already guarantee elsewhere.

def alpha_beta(board, depth, alpha, beta, maximizing, depth_from_root=0):
    if depth == 0 or board.is_game_over():
        return evaluate(board, depth_from_root), 1

    nodes_visited = 1
    if maximizing:
        best_score = -INFINITY
        for move in board.legal_moves:
            board.push(move)
            score, child_nodes = alpha_beta(
                board, depth - 1, alpha, beta, False, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break  # beta cut-off: the minimiser already has a better option
        return best_score, nodes_visited
    else:
        best_score = INFINITY
        for move in board.legal_moves:
            board.push(move)
            score, child_nodes = alpha_beta(
                board, depth - 1, alpha, beta, True, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if alpha >= beta:
                break  # alpha cut-off: the maximiser already has a better option
        return best_score, nodes_visited


def alpha_beta_root(board, depth):
    """Same idea as minimax_root, using alpha_beta for the deeper search."""
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    alpha, beta = -INFINITY, INFINITY
    nodes_visited = 1

    for move in board.legal_moves:
        board.push(move)
        score, child_nodes = alpha_beta(board, depth - 1, alpha, beta, not maximizing, 1)
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move, best_score, nodes_visited


# ============================================================
# Step 5: alpha-beta with move ordering
# ============================================================
# Same algorithm as alpha_beta above, with one addition: before
# looping over the moves, `order_moves` (engine/ordering.py) puts the
# most promising-looking ones first, so a cut-off -- which can only
# happen once we've found a move good enough to trigger one -- tends
# to arrive sooner and prune more of the tree.
#
# `killers` is a single KillerMoves table shared across the whole
# search (created once at the root, passed down by reference), so a
# quiet move that caused a cut-off in one branch helps order moves in
# every other branch at the same depth, not just its own.

def alpha_beta_ordered(board, depth, alpha, beta, maximizing, killers, depth_from_root=0):
    if depth == 0 or board.is_game_over():
        return evaluate(board, depth_from_root), 1

    nodes_visited = 1
    moves = order_moves(board, list(board.legal_moves), depth, killers)

    if maximizing:
        best_score = -INFINITY
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_ordered(
                board, depth - 1, alpha, beta, False, killers, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break
        return best_score, nodes_visited
    else:
        best_score = INFINITY
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_ordered(
                board, depth - 1, alpha, beta, True, killers, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break
        return best_score, nodes_visited


def alpha_beta_ordered_root(board, depth):
    """Same idea as alpha_beta_root, using move ordering throughout."""
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    alpha, beta = -INFINITY, INFINITY
    nodes_visited = 1
    killers = KillerMoves()

    moves = order_moves(board, list(board.legal_moves), depth, killers)
    for move in moves:
        board.push(move)
        score, child_nodes = alpha_beta_ordered(
            board, depth - 1, alpha, beta, not maximizing, killers, 1
        )
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move, best_score, nodes_visited


# ============================================================
# Step 6: quiescence search
# ============================================================
# A search that stops dead at the depth limit suffers from the
# "horizon effect": if the last move it looked at was "win a queen",
# it reports a great score even when the very next move (one ply
# beyond its horizon) is "lose a rook back". Quiescence search fixes
# this by not stopping at a limit mid-exchange: once the normal search
# runs out of depth, it keeps looking at CAPTURES ONLY until no more
# captures are available (a "quiet" position), then evaluates that.
#
# This uses a "stand pat" score: the plain evaluation of the current
# position, treated as a result the side to move could choose simply
# by not capturing anything. If that is already good enough to cause
# a cut-off, we stop immediately (most positions are not mid-exchange,
# so this keeps quiescence cheap on average).
#
# `qdepth` caps how many extra capture-only plies we allow, as a
# safety net: a long forced sequence of captures is rare but not
# impossible, and we would rather stop a little early than risk a very
# long recursion.

MAX_QUIESCENCE_PLIES = 8


def quiescence(board, alpha, beta, maximizing, depth_from_root, qdepth=0):
    nodes_visited = 1
    stand_pat = evaluate(board, depth_from_root)

    if maximizing:
        best_score = stand_pat
        if best_score >= beta or qdepth >= MAX_QUIESCENCE_PLIES:
            return best_score, nodes_visited
        alpha = max(alpha, best_score)
    else:
        best_score = stand_pat
        if best_score <= alpha or qdepth >= MAX_QUIESCENCE_PLIES:
            return best_score, nodes_visited
        beta = min(beta, best_score)

    captures = [move for move in board.legal_moves if board.is_capture(move)]
    captures = order_moves(board, captures, depth=0, killers=None)

    for move in captures:
        board.push(move)
        score, child_nodes = quiescence(
            board, alpha, beta, not maximizing, depth_from_root + 1, qdepth + 1
        )
        board.pop()
        nodes_visited += child_nodes

        if maximizing:
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
        else:
            best_score = min(best_score, score)
            beta = min(beta, best_score)
        if alpha >= beta:
            break

    return best_score, nodes_visited


# ============================================================
# Step 6 (continued): alpha-beta + ordering + quiescence
# ============================================================
# The strongest search so far: it combines every step up to this
# point. The only change from `alpha_beta_ordered` is what happens at
# the depth limit -- instead of evaluating the position as-is, it
# calls `quiescence` to settle any capture sequence in progress first.

def alpha_beta_quiescent(board, depth, alpha, beta, maximizing, killers, depth_from_root=0):
    if depth == 0 or board.is_game_over():
        return quiescence(board, alpha, beta, maximizing, depth_from_root)

    nodes_visited = 1
    moves = order_moves(board, list(board.legal_moves), depth, killers)

    if maximizing:
        best_score = -INFINITY
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_quiescent(
                board, depth - 1, alpha, beta, False, killers, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break
        return best_score, nodes_visited
    else:
        best_score = INFINITY
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_quiescent(
                board, depth - 1, alpha, beta, True, killers, depth_from_root + 1
            )
            board.pop()
            nodes_visited += child_nodes
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break
        return best_score, nodes_visited


def alpha_beta_quiescent_root(board, depth):
    """Same idea as alpha_beta_ordered_root, settling captures at the leaves."""
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    alpha, beta = -INFINITY, INFINITY
    nodes_visited = 1
    killers = KillerMoves()

    moves = order_moves(board, list(board.legal_moves), depth, killers)
    for move in moves:
        board.push(move)
        score, child_nodes = alpha_beta_quiescent(
            board, depth - 1, alpha, beta, not maximizing, killers, 1
        )
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move, best_score, nodes_visited


def _alpha_beta_quiescent_root_ordered(board, depth, killers, preferred_move):
    """
    Like `alpha_beta_quiescent_root`, but lets the caller supply a
    `killers` table to keep across searches and a `preferred_move` to
    try first at the root -- the two things iterative deepening
    (below) reuses between depths.
    """
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    alpha, beta = -INFINITY, INFINITY
    nodes_visited = 1

    moves = order_moves(board, list(board.legal_moves), depth, killers, preferred_move)
    for move in moves:
        board.push(move)
        score, child_nodes = alpha_beta_quiescent(
            board, depth - 1, alpha, beta, not maximizing, killers, 1
        )
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move, best_score, nodes_visited


# ============================================================
# Step 7: iterative deepening with a time budget
# ============================================================
# A fixed search depth has two problems in a real game: too shallow
# and the engine misses things, too deep and it misses the clock.
# Iterative deepening solves both by searching depth 1, then depth 2,
# then depth 3, ... and stopping when the time budget runs out --
# always keeping the best move found by the last depth that finished
# completely. This makes the search "anytime": it always has a legal
# move ready, and it simply uses whatever time it's given to make
# that move as good as it can.
#
# Two things are reused across depths, which is what makes searching
# depth 2 after depth 1 cheaper than searching depth 2 from scratch:
#   - `killers`: a single KillerMoves table, since a quiet move that
#     caused a cut-off at depth 3 is still a reasonable guess at depth 4.
#   - `preferred_move`: the best move found at the *previous* depth is
#     tried first at the root of the next depth (see `ordering.py`).
#     It is usually still a very good move, so trying it first tends
#     to produce an early cut-off and prune more of the new, deeper tree.
#
# Simplification (explained plainly, in keeping with the rest of this
# project): we only check the clock *between* depths, not *during* one.
# A proper engine checks the clock from inside the search itself and
# unwinds early if it runs out mid-depth, which is more code for a gain
# that barely matters at the depths this engine reaches (a few seconds
# at most per depth -- see METHODOLOGY.md). If a single depth happens
# to take a while, the search can finish a little after the budget;
# it never returns an incomplete, half-searched depth's move, since
# that could easily be worse than the previous depth's answer.

def iterative_deepening_root(board, time_limit_seconds, max_depth=99):
    """
    Returns (best_move, best_score, total_nodes, depth_reached,
    per_depth_stats). `per_depth_stats` is a list of
    (depth, score, nodes, seconds) for every depth that finished in
    time, useful for the report ("how good is the move after N
    seconds?") and for choosing a sensible time budget per move.
    """
    start_time = time.perf_counter()
    killers = KillerMoves()
    preferred_move = None

    best_move = None
    best_score = None
    total_nodes = 0
    depth_reached = 0
    per_depth_stats = []

    for depth in range(1, max_depth + 1):
        if time.perf_counter() - start_time >= time_limit_seconds:
            break

        depth_start = time.perf_counter()
        move, score, nodes = _alpha_beta_quiescent_root_ordered(
            board, depth, killers, preferred_move
        )
        depth_seconds = time.perf_counter() - depth_start

        best_move, best_score = move, score
        preferred_move = move
        total_nodes += nodes
        depth_reached = depth
        per_depth_stats.append((depth, score, nodes, depth_seconds))

        # A checkmate has been found and proven optimal -- searching
        # deeper cannot improve on "I can force mate", so stop early.
        if abs(score) >= MATE_SCORE - max_depth:
            break

    return best_move, best_score, total_nodes, depth_reached, per_depth_stats


# ============================================================
# Step 8: alpha-beta + ordering + quiescence + transposition table
# ============================================================
# Same algorithm as `alpha_beta_quiescent`, with one addition at the
# start and end of every node: check the transposition table
# (hashing.py) before searching, and record what was learned after.
#
# A stored result is only trusted when:
#   - it was computed by a search at least as deep as the one asking
#     (a shallow old answer can't answer a deeper new question), and
#   - its "flag" (exact / lower bound / upper bound -- see
#     hashing.py) is tight enough for the *current* alpha/beta window
#     to safely reuse, exactly like a normal alpha-beta cut-off would.
#
# We only cache nodes with depth >= 1 -- the leaves (depth 0) hand off
# to `quiescence`, which does its own internal searching and bounding
# that doesn't map cleanly onto a single depth/flag/score triple, so
# caching it is left out here to keep the table's meaning simple.

class SearchTimeout(Exception):
    """Raised inside a search when its deadline passes (Step 10, see below)."""


def alpha_beta_tt(board, depth, alpha, beta, maximizing, killers, tt, depth_from_root=0,
                  deadline=None):
    if deadline is not None and time.perf_counter() > deadline:
        raise SearchTimeout()
    if depth == 0 or board.is_game_over():
        return quiescence(board, alpha, beta, maximizing, depth_from_root)

    key = zobrist_hash(board)
    original_alpha, original_beta = alpha, beta
    tt_score, tt_move = tt.lookup(key, depth, alpha, beta)
    if tt_score is not None:
        return tt_score, 1

    nodes_visited = 1
    moves = order_moves(board, list(board.legal_moves), depth, killers, tt_move)

    if maximizing:
        best_score = -INFINITY
        best_move = None
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_tt(
                board, depth - 1, alpha, beta, False, killers, tt, depth_from_root + 1,
                deadline,
            )
            board.pop()
            nodes_visited += child_nodes
            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break
    else:
        best_score = INFINITY
        best_move = None
        for move in moves:
            board.push(move)
            score, child_nodes = alpha_beta_tt(
                board, depth - 1, alpha, beta, True, killers, tt, depth_from_root + 1,
                deadline,
            )
            board.pop()
            nodes_visited += child_nodes
            if score < best_score:
                best_score = score
                best_move = move
            beta = min(beta, best_score)
            if alpha >= beta:
                if not board.is_capture(move):
                    killers.record(depth, move)
                break

    if best_score <= original_alpha:
        flag = UPPER_BOUND  # nothing we found was even as good as alpha
    elif best_score >= original_beta:
        flag = LOWER_BOUND  # a beta cut-off happened: this is a floor, not the exact value
    else:
        flag = EXACT
    tt.store(key, depth, best_score, flag, best_move)

    return best_score, nodes_visited


def _alpha_beta_tt_root(board, depth, killers, tt, preferred_move, deadline=None):
    maximizing = board.turn == chess.WHITE
    best_move = None
    best_score = -INFINITY if maximizing else INFINITY
    alpha, beta = -INFINITY, INFINITY
    nodes_visited = 1

    moves = order_moves(board, list(board.legal_moves), depth, killers, preferred_move)
    for move in moves:
        board.push(move)
        score, child_nodes = alpha_beta_tt(
            board, depth - 1, alpha, beta, not maximizing, killers, tt, 1, deadline
        )
        board.pop()
        nodes_visited += child_nodes

        better = (score > best_score) if maximizing else (score < best_score)
        if better:
            best_score = score
            best_move = move
        if maximizing:
            alpha = max(alpha, best_score)
        else:
            beta = min(beta, best_score)

    return best_move, best_score, nodes_visited


def alpha_beta_tt_root(board, depth, tt=None):
    """
    One-shot version (builds its own killers/TT if not given) for
    tests and simple comparisons. For real play, use
    `iterative_deepening_tt_root`, which keeps one table across the
    whole game.
    """
    # NOTE: deliberately `is None`, not `tt or ...` -- an empty but
    # perfectly valid TranspositionTable() is falsy (it defines
    # __len__, which Python uses for truthiness when there's no
    # __bool__), so `or` would silently throw away a real, empty table
    # the caller passed in and use a fresh internal one instead.
    return _alpha_beta_tt_root(
        board, depth, KillerMoves(), tt if tt is not None else TranspositionTable(), None
    )


def iterative_deepening_tt_root(board, time_limit_seconds, tt=None, max_depth=99,
                                stop_mid_depth=False):
    """
    Same idea as `iterative_deepening_root` (Step 7), but every depth
    shares one transposition table (kept across depths, and reusable
    across moves in the same game if the caller passes its own `tt`
    in and keeps it). Returns the same shape of result, plus the
    table's hit count for the report.

    stop_mid_depth=True (Step 10, used for real games): a depth that is
    still running when the time budget runs out is abandoned, and the
    last *finished* depth's move is played. Depth 1 always finishes, so
    there is always a move. Without it, a depth that starts just before
    the budget ends runs to completion, which can take many times the
    budget.
    """
    start_time = time.perf_counter()
    killers = KillerMoves()
    tt = tt if tt is not None else TranspositionTable()
    preferred_move = None

    best_move = None
    best_score = None
    total_nodes = 0
    depth_reached = 0
    per_depth_stats = []

    moves_before = len(board.move_stack)

    for depth in range(1, max_depth + 1):
        if time.perf_counter() - start_time >= time_limit_seconds:
            break

        depth_start = time.perf_counter()
        deadline = None
        if stop_mid_depth and depth > 1:
            deadline = start_time + time_limit_seconds
        try:
            move, score, nodes = _alpha_beta_tt_root(
                board, depth, killers, tt, preferred_move, deadline
            )
        except SearchTimeout:
            # The search stopped in the middle of the tree: undo the
            # moves it had pushed, then keep the previous, fully
            # searched depth's answer.
            while len(board.move_stack) > moves_before:
                board.pop()
            break
        depth_seconds = time.perf_counter() - depth_start

        best_move, best_score = move, score
        preferred_move = move
        total_nodes += nodes
        depth_reached = depth
        per_depth_stats.append((depth, score, nodes, depth_seconds))

        if abs(score) >= MATE_SCORE - max_depth:
            break

    return best_move, best_score, total_nodes, depth_reached, per_depth_stats, tt


# ============================================================
# Step 10: how long to think in a real game
# ============================================================
# A fixed "3 seconds per move" ignores the clock: in a 3+0 game, 40
# moves at 3s (plus any overrun) is most of Turk's time. Like a human,
# Turk now spends roughly 1/30 of what's left on its clock plus the
# increment, never more than its level allows.

MOVES_TO_PLAN_FOR = 30


def time_budget(level_seconds, clock_seconds=None, increment_seconds=0):
    """Seconds Turk may think for this move."""
    if clock_seconds is None:
        return level_seconds
    from_clock = clock_seconds / MOVES_TO_PLAN_FOR + increment_seconds
    # Never plan to use more than half of what is left.
    from_clock = min(from_clock, clock_seconds / 2)
    return max(0.05, min(level_seconds, from_clock))
