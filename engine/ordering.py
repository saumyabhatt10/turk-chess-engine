"""
Step 5: move ordering.

Alpha-beta (engine/search.py) only prunes well if the *best* move at a
node happens to be searched early -- a cut-off can only happen after
the move that causes it has been found. This file supplies two cheap,
well-known ways to guess which moves are promising before actually
searching them:

  MVV-LVA        -- "Most Valuable Victim, Least Valuable Attacker".
                     Look at captures first, and among captures prefer
                     ones where we take a big piece with a small one
                     (pawn takes queen) over the reverse (queen takes
                     pawn), because the big-piece-for-small-piece trade
                     is usually good for us regardless of what else is
                     on the board.
  Killer moves   -- a *quiet* (non-capture) move that caused a cut-off
                     at the same depth in a *different* branch of the
                     tree is probably good here too (e.g. a strong
                     positional move, or a check), so we try it early
                     next time we reach that depth.

Both are heuristics: guesses about move quality that cost almost
nothing to compute, used only to decide search *order*, never to skip
a move outright. Alpha-beta with these still searches every move that
survives pruning -- it just tends to prune more, sooner.
"""

import chess

from evaluation import PIECE_VALUES

# How many killer moves we remember per ply. Two is the standard
# choice in teaching engines: enough to catch the common case of two
# good quiet replies at a given depth, cheap to store and check.
KILLERS_PER_PLY = 2


def mvv_lva_score(board, move):
    """
    Higher = more promising capture. Victim value dominates (a big
    prize is a big prize), attacker value breaks ties in favour of
    risking our cheapest piece.
    """
    victim = board.piece_at(move.to_square)
    if victim is None:
        if move.promotion:
            # A promotion is not a capture, but it is also usually a
            # strong, forcing move worth trying early.
            return PIECE_VALUES[move.promotion]
        return 0

    attacker = board.piece_at(move.from_square)
    attacker_value = PIECE_VALUES[attacker.piece_type] if attacker else 0
    # Scale the victim's value up so it always outweighs the attacker
    # term: a queen-takes-pawn (900, attacker 900) must still rank
    # below a pawn-takes-queen (900, attacker 100).
    return PIECE_VALUES[victim.piece_type] * 100 - attacker_value


class KillerMoves:
    """Remembers up to KILLERS_PER_PLY quiet moves that caused a
    cut-off at each search depth, across the whole search so far."""

    def __init__(self):
        self._killers = {}  # depth -> list of moves, most recent first

    def moves_at(self, depth):
        return self._killers.get(depth, [])

    def record(self, depth, move):
        moves = self._killers.setdefault(depth, [])
        if move in moves:
            return
        moves.insert(0, move)
        del moves[KILLERS_PER_PLY:]


def order_moves(board, moves, depth, killers, preferred_move=None):
    """
    Sorts `moves` best-guess-first:
      0. `preferred_move`, if given -- e.g. the best move found for this
         position at the previous, shallower depth of an iterative
         deepening search (see search.py). It is the single best guess
         we have, so it is tried before everything else.
      1. Captures and promotions, by MVV-LVA (highest score first).
      2. Killer moves remembered for this depth.
      3. Everything else, in whatever order python-chess gave it.
    """
    killer_moves = killers.moves_at(depth) if killers else []

    def sort_key(move):
        if move == preferred_move:
            return (3, 0)
        capture_score = mvv_lva_score(board, move)
        if capture_score > 0:
            return (2, capture_score)
        if move in killer_moves:
            # Earlier in the killer list (more recently useful) ranks higher.
            return (1, -killer_moves.index(move))
        return (0, 0)

    return sorted(moves, key=sort_key, reverse=True)
