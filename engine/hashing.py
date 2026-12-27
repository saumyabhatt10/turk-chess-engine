"""
Step 8: Zobrist hashing and the transposition table.

The same position can be reached by different move orders (1.e4 e5
2.Nf3 gives the same board as 1.Nf3 e5 2.e4), so a search that doesn't
notice this re-does the same work twice. A **transposition table**
fixes that: a cache from "position" to "what we already learned about
it", checked at the start of every search node.

To use a plain dict as that cache we need a cheap, fixed-size key for
a position -- comparing whole boards would be slow, and python-chess's
own board object isn't hashable the way we need. **Zobrist hashing**
builds that key: pick one random 64-bit number for every (piece type,
colour, square) combination, one for the side to move, one for each
castling right, and one for each en-passant file, all fixed at start-
up. A position's hash is all of the numbers that apply to it, XORed
together. XOR is its own inverse, so this also makes the hash cheap to
*update* incrementally after a move rather than recomputed from
scratch -- a detail real engines rely on for speed, which we don't
need yet since our boards are small and rehashing from scratch is
still fast enough here (kept simple, see METHODOLOGY.md).

Two different positions landing on the exact same 64-bit number
("a collision") is possible but astronomically unlikely -- there are
2^64 possible hashes and our searches look at a few million positions
at most, so we accept the risk rather than add code to detect it.
"""

import random

import chess

# A fixed seed makes the Zobrist numbers the same every run, which
# makes node counts and test results reproducible between runs --
# useful while debugging and while writing the report. The exact
# numbers don't matter, only that they are random-looking and fixed.
_RNG = random.Random(20261016)


def _random_64bit():
    return _RNG.getrandbits(64)


# One random number per (piece type, colour, square): 6 piece types x
# 2 colours x 64 squares.
PIECE_SQUARE_KEYS = {
    (piece_type, color): [_random_64bit() for _ in range(64)]
    for piece_type in chess.PIECE_TYPES
    for color in (chess.WHITE, chess.BLACK)
}

# One number for whose turn it is, XORed in only when it's Black to move.
SIDE_TO_MOVE_KEY = _random_64bit()

# One number per castling right (White/Black, kingside/queenside).
CASTLING_KEYS = {
    "K": _random_64bit(),
    "Q": _random_64bit(),
    "k": _random_64bit(),
    "q": _random_64bit(),
}

# One number per file (a-h) an en-passant capture could happen on.
EN_PASSANT_FILE_KEYS = [_random_64bit() for _ in range(8)]


def zobrist_hash(board):
    """Computes the Zobrist hash of `board` from scratch."""
    h = 0

    for square, piece in board.piece_map().items():
        h ^= PIECE_SQUARE_KEYS[(piece.piece_type, piece.color)][square]

    if board.turn == chess.BLACK:
        h ^= SIDE_TO_MOVE_KEY

    if board.has_kingside_castling_rights(chess.WHITE):
        h ^= CASTLING_KEYS["K"]
    if board.has_queenside_castling_rights(chess.WHITE):
        h ^= CASTLING_KEYS["Q"]
    if board.has_kingside_castling_rights(chess.BLACK):
        h ^= CASTLING_KEYS["k"]
    if board.has_queenside_castling_rights(chess.BLACK):
        h ^= CASTLING_KEYS["q"]

    if board.ep_square is not None:
        h ^= EN_PASSANT_FILE_KEYS[chess.square_file(board.ep_square)]

    return h


# ============================================================
# The transposition table
# ============================================================
# For each position we've already searched, we remember:
#   depth       -- how many plies deep that search looked. A stored
#                  result is only trustworthy for a *new* search that
#                  looks at least that deep (otherwise it's answering
#                  a harder question than the current one is asking).
#   score       -- the score alpha-beta settled on.
#   flag        -- what kind of score it is (see below), because
#                  alpha-beta cutoffs mean we don't always get the
#                  position's *exact* value, only a bound on it.
#   best_move   -- the move that produced this score, reused as the
#                  `preferred_move` to try first if we visit this
#                  position again (same idea as Step 7's PV move).
#
# The `flag` matters because of *why* a score was returned:
#   EXACT       -- the full search finished normally: this is the
#                  position's true score.
#   LOWER_BOUND -- a beta cut-off happened: the position is *at least*
#                  this good for the side to move, but we stopped
#                  looking once we knew the opponent would avoid it,
#                  so we never found out exactly how good.
#   UPPER_BOUND -- the maximiser/minimiser never found anything to
#                  improve on alpha/beta: the position is *at most*
#                  this good, we just don't know the real value.
# A stored bound can still safely cause a cut-off in a later search
# using the same alpha/beta logic; only an EXACT score can be returned
# outright as "the" score.

EXACT = 0
LOWER_BOUND = 1
UPPER_BOUND = 2


class TranspositionTable:
    """A dict-backed cache from Zobrist hash to what we learned there."""

    def __init__(self):
        self._table = {}
        self.hits = 0  # how many times a stored entry was usable

    def __len__(self):
        return len(self._table)

    def lookup(self, key, depth, alpha, beta):
        """
        Returns a usable (score, best_move) if this position was
        already searched to at least `depth` and the stored bound is
        tight enough to trust at the current alpha/beta window,
        otherwise (None, best_move_or_None) -- the best move, if we
        have one, is still useful as a move-ordering hint even when
        the score itself can't be reused.
        """
        entry = self._table.get(key)
        if entry is None:
            return None, None

        stored_depth, score, flag, best_move = entry
        if stored_depth < depth:
            return None, best_move

        if flag == EXACT:
            self.hits += 1
            return score, best_move
        if flag == LOWER_BOUND and score >= beta:
            self.hits += 1
            return score, best_move
        if flag == UPPER_BOUND and score <= alpha:
            self.hits += 1
            return score, best_move

        return None, best_move

    def store(self, key, depth, score, flag, best_move):
        # Always keep the deepest search we've done for a position:
        # a shallower, older entry is less trustworthy and should not
        # overwrite a deeper one we already have.
        existing = self._table.get(key)
        if existing is not None and existing[0] > depth:
            return
        self._table[key] = (depth, score, flag, best_move)
