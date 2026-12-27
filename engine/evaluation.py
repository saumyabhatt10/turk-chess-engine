"""
Step 2 of the Turk engine: the evaluation function U(s).

This scores a chess position in centipawns (1 pawn = 100) from White's
point of view: positive means White is better, negative means Black is
better. Every search algorithm later (minimax, alpha-beta, ...) just
calls `evaluate(board)` at the positions it wants to compare -- the
evaluation itself knows nothing about search.

The score is built from five simple, well-known ideas, in order of how
much they matter:
  1. Material       -- who has more pieces, weighted by piece value.
  2. Piece-square    -- is each piece on a good square for it?
  3. Pawn structure -- doubled/isolated pawns are weak, passed pawns are strong.
  4. King safety    -- is the king's shelter of pawns still there?
  5. Mobility       -- having more legal moves available is generally good.

We use python-chess only to read the board (piece_at, legal_moves, ...).
No part of the scoring itself comes from a library.
"""

import chess

# ============================================================
# 1. Material
# ============================================================

# Standard values in centipawns. The king has no material value: it is
# never captured, so it never needs one here.
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# ============================================================
# 2. Piece-square tables
# ============================================================
# Each table is a bonus/penalty (in centipawns) for a piece standing on
# a given square, written for WHITE with White's own home row (rank 1)
# first. For Black we flip the board vertically before looking the
# square up, since the same ideas apply mirrored (a knight likes the
# centre whichever side it is on).
#
# These are the well-known "standard" piece-square tables used in many
# teaching engines (e.g. the ones in the chess programming wiki). We
# did not invent the numbers; we picked simple, widely-used values and
# kept them small compared to material, so they nudge piece placement
# without overriding material decisions.

PAWN_TABLE = [
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10, -20, -20,  10,  10,   5,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,   5,  10,  25,  25,  10,   5,   5,
     10,  10,  20,  30,  30,  20,  10,  10,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_TABLE = [
      0,   0,   0,   5,   5,   0,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      5,  10,  10,  10,  10,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
]

QUEEN_TABLE = [
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
]

# Two king tables: the king wants to stay safe behind pawns in the
# middlegame, but active and central in the endgame (it becomes an
# attacking piece once there are few pieces left to mate it with).
KING_MIDDLEGAME_TABLE = [
     20,  30,  10,   0,   0,  10,  30,  20,
     20,  20,   0,   0,   0,   0,  20,  20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
]

KING_ENDGAME_TABLE = [
    -50, -30, -30, -30, -30, -30, -30, -50,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -50, -40, -30, -20, -20, -30, -40, -50,
]

PIECE_SQUARE_TABLES = {
    chess.PAWN: PAWN_TABLE,
    chess.KNIGHT: KNIGHT_TABLE,
    chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE,
    chess.QUEEN: QUEEN_TABLE,
}

# Material left on the board (excluding kings and pawns) below which we
# treat the position as an endgame for the king table. A queen + a
# minor piece or less per side is roughly this range.
ENDGAME_MATERIAL_THRESHOLD = 1300


def _table_value(table, square, color):
    """Looks a piece-square table up for a square, flipping it for Black."""
    if color == chess.WHITE:
        return table[square]
    # chess.square_mirror flips a square vertically (rank 1 <-> rank 8),
    # which is exactly the flip we want: Black's "back rank" becomes the
    # table's rank-1 row, same as White's.
    return table[chess.square_mirror(square)]


# ============================================================
# 3. Pawn structure
# ============================================================
# Pawns on the same file as a friendly pawn are "doubled" (they block
# each other). A pawn with no friendly pawn on an adjacent file is
# "isolated" (nothing can ever defend it with a pawn). A pawn with no
# enemy pawn in front of it on its own file or the two neighbouring
# files is "passed" -- nothing but pieces can stop it reaching the end.

DOUBLED_PAWN_PENALTY = 15
ISOLATED_PAWN_PENALTY = 20
# Bonus per passed pawn, indexed by how many ranks it has advanced from
# its own side's second rank (0 = just moved off the start, 5 = one
# step from promoting). Further advanced passed pawns are much more
# dangerous, so the bonus grows quickly near the end.
PASSED_PAWN_BONUS = [0, 10, 15, 25, 40, 60, 90]


def _pawn_structure_score(board, color):
    pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    score = 0

    files_with_pawn = [0] * 8
    for square in pawns:
        files_with_pawn[chess.square_file(square)] += 1

    for square in pawns:
        file = chess.square_file(square)
        rank = chess.square_rank(square)

        # Doubled: more than one of our pawns on this file. Counted once
        # per extra pawn on the file, so a tripled pawn is penalised twice.
        if files_with_pawn[file] > 1:
            score -= DOUBLED_PAWN_PENALTY

        # Isolated: no friendly pawn on the file to the left or right.
        left_has_pawn = file > 0 and files_with_pawn[file - 1] > 0
        right_has_pawn = file < 7 and files_with_pawn[file + 1] > 0
        if not left_has_pawn and not right_has_pawn:
            score -= ISOLATED_PAWN_PENALTY

        # Passed: no enemy pawn on this file or the two adjacent files,
        # at or ahead of our pawn (from our side's point of view).
        is_passed = True
        for enemy_square in enemy_pawns:
            enemy_file = chess.square_file(enemy_square)
            if abs(enemy_file - file) > 1:
                continue
            enemy_rank = chess.square_rank(enemy_square)
            ahead = enemy_rank > rank if color == chess.WHITE else enemy_rank < rank
            if ahead:
                is_passed = False
                break
        if is_passed:
            steps_advanced = (rank - 1) if color == chess.WHITE else (6 - rank)
            steps_advanced = max(0, min(steps_advanced, len(PASSED_PAWN_BONUS) - 1))
            score += PASSED_PAWN_BONUS[steps_advanced]

    return score


# ============================================================
# 4. King safety
# ============================================================
# A simple, cheap proxy for king safety: how many of the three pawns
# that would normally shield a castled king (in front of the king and
# its two neighbouring files) are still there. This only looks at
# pawns, not piece attacks -- a full "king attack" evaluation is a
# search topic of its own, and the proposal only asks for king safety
# as one ingredient among several, kept simple like the rest.

KING_SHIELD_BONUS = 10


def _king_safety_score(board, color):
    king_square = board.king(color)
    if king_square is None:
        return 0

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)
    shield_rank = king_rank + 1 if color == chess.WHITE else king_rank - 1
    if not 0 <= shield_rank <= 7:
        return 0

    score = 0
    for file in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
        square = chess.square(file, shield_rank)
        piece = board.piece_at(square)
        if piece and piece.piece_type == chess.PAWN and piece.color == color:
            score += KING_SHIELD_BONUS
    return score


# ============================================================
# 5. Mobility
# ============================================================
# Counting a side's own moves is easy with python-chess's
# `legal_moves`, but that only works for the side to move, and it is
# expensive: for every candidate move it also checks whether making
# that move would leave the mover's own king in check. For a score
# that only cares about *how many* moves are roughly available, not
# which ones, `pseudo_legal_moves` -- the moves a piece could make by
# its own movement rules, before checking what that does to the king
# -- is a much cheaper stand-in. It slightly over-counts in positions
# with pins, but that is a small, rare inaccuracy worth trading for
# speed in a feature that is already only a small part of the score.
#
# To score mobility for whichever side is *not* currently to move, we
# temporarily hand them the move (a "null move": nothing on the board
# changes except whose turn it is) and count the same way, then hand
# the move back.

MOBILITY_WEIGHT = 2


def _mobility_score(board, color):
    if board.turn == color:
        return len(list(board.pseudo_legal_moves))
    board.push(chess.Move.null())
    try:
        return len(list(board.pseudo_legal_moves))
    finally:
        board.pop()


# ============================================================
# Putting it together
# ============================================================

MATE_SCORE = 100_000


def _non_pawn_material(board, color):
    """Material excluding pawns and kings, used to detect the endgame."""
    total = 0
    for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += len(board.pieces(piece_type, color)) * PIECE_VALUES[piece_type]
    return total


def _side_score(board, color, is_endgame):
    score = 0

    for piece_type, table in PIECE_SQUARE_TABLES.items():
        for square in board.pieces(piece_type, color):
            score += PIECE_VALUES[piece_type]
            score += _table_value(table, square, color)

    king_square = board.king(color)
    if king_square is not None:
        king_table = KING_ENDGAME_TABLE if is_endgame else KING_MIDDLEGAME_TABLE
        score += _table_value(king_table, king_square, color)

    score += _pawn_structure_score(board, color)
    score += _king_safety_score(board, color)
    score += _mobility_score(board, color) * MOBILITY_WEIGHT

    return score


def evaluate(board, depth_from_root=0):
    """
    Scores `board` in centipawns from White's point of view.

    `depth_from_root` lets checkmate scores prefer the *fastest* mate:
    a mate found one ply deeper in the search gets a slightly smaller
    score than one found immediately, so the search always walks
    towards the nearest mate instead of being happy with any mate.
    Pass 0 (the default) if you just want a plain position score.
    """
    if board.is_checkmate():
        # The side to move has been mated, so the *other* side is
        # winning. Subtracting depth_from_root makes a closer mate
        # score higher in absolute value than a further one.
        mate_score = MATE_SCORE - depth_from_root
        return -mate_score if board.turn == chess.WHITE else mate_score

    # `board.halfmove_clock` (moves since the last pawn move or capture)
    # already tells us the 50-move rule is in effect once it reaches
    # 100, with no extra work. `is_repetition()` only re-scans the move
    # history, which is cheap when there has been no repetition yet
    # (the common case) but checking it at every single node of a deep
    # search still adds up, so threefold repetition is left for the
    # transposition table (Step 8) to catch instead -- it is rare for
    # a repeated position to matter within the few plies we search
    # before then.
    if board.is_stalemate() or board.is_insufficient_material() or \
            board.halfmove_clock >= 100:
        return 0

    is_endgame = (
        _non_pawn_material(board, chess.WHITE) <= ENDGAME_MATERIAL_THRESHOLD
        and _non_pawn_material(board, chess.BLACK) <= ENDGAME_MATERIAL_THRESHOLD
    )

    white_score = _side_score(board, chess.WHITE, is_endgame)
    black_score = _side_score(board, chess.BLACK, is_endgame)
    return white_score - black_score
