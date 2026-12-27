"""
Reads a game from pasted text: PGN (lichess / chess.com exports), a
plain SAN move list, UCI moves, or a FEN followed by moves.

Used by review.py (pygame) and by the website server. No pygame here.
"""

import io
import logging
import re

import chess
import chess.pgn

UCI_MOVE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
MOVE_NUMBER = re.compile(r"^\d+\.(\.\.)?$")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}
TIME_CONTROL = re.compile(r"^(\d+)(?:\+(\d+))?$")
DEFAULT_TIME_CONTROL = "300+0"

# python-chess logs PGN errors itself; we show them on screen instead.
logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)


# ============================================================
# Parsing the pasted text
# ============================================================


def parse_move_list(board, text):
    """SAN or UCI moves (move numbers and results are skipped)."""
    sans = []
    board = board.copy()
    text = re.sub(r"\{[^}]*\}", " ", text)  # drop comments
    for token in text.split():
        token = re.sub(r"^\d+\.(\.\.)?", "", token)  # "12.e4" -> "e4"
        if not token or MOVE_NUMBER.match(token) or token in RESULTS:
            continue
        try:
            if UCI_MOVE.match(token):
                move = chess.Move.from_uci(token)
                if move not in board.legal_moves:
                    raise ValueError
            else:
                move = board.parse_san(token.rstrip("?!"))
        except ValueError:
            raise ValueError(f"'{token}' is not a legal move here "
                             f"(move {len(sans) // 2 + 1}).")
        sans.append(board.san(move))
        board.push(move)
    return sans


def parse_time_control(value):
    """'300+0' -> '300+0', chess.com's '180' -> '180+0', '-' -> None."""
    match = TIME_CONTROL.match((value or "").strip())
    if not match:
        return None
    return f"{match.group(1)}+{match.group(2) or 0}"


def parse_game_text(text):
    """
    Returns a dict describing the game, or raises ValueError with a
    message for the user.
    """
    text = text.strip()
    if not text:
        raise ValueError("The clipboard is empty.")

    info = {"headers": {}, "clocks": None, "notes": []}
    first_line, _, rest = text.partition("\n")

    # ---- FEN (+ moves) ----
    fen_board = None
    if first_line.count("/") == 7:
        try:
            fen_board = chess.Board(first_line.strip())
        except ValueError:
            raise ValueError("The first line looks like a FEN but is not valid.")

    if fen_board is not None:
        if not rest.strip():
            raise ValueError(
                "A FEN is one position with no moves, so there is nothing to "
                "rate. Paste the FEN, then the moves played from it on the "
                "next line."
            )
        info["start"] = fen_board
        info["sans"] = parse_move_list(fen_board, rest)

    # ---- plain UCI list ----
    elif all(UCI_MOVE.match(t) for t in text.split()):
        info["start"] = chess.Board()
        info["sans"] = parse_move_list(info["start"], text)

    # ---- PGN or SAN move list (python-chess reads both) ----
    else:
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            raise ValueError("Could not read a game from the pasted text.")
        if game.errors:
            # e.g. "illegal san: 'Ke3' in <fen> while parsing ..."
            detail = str(game.errors[0]).split(" in ")[0]
            raise ValueError(f"Could not read the game ({detail}).")
        info["headers"] = dict(game.headers)
        info["start"] = game.board()
        board = game.board()
        sans, clocks = [], []
        for node in game.mainline():
            sans.append(board.san(node.move))
            board.push(node.move)
            clock = node.clock()
            clocks.append(None if clock is None else int(clock))
        info["sans"] = sans
        if any(c is not None for c in clocks):
            info["clocks"] = clocks

    if not info["sans"]:
        raise ValueError("No chess moves found in the pasted text.")
    if len(info["sans"]) < 2:
        raise ValueError("The game needs at least one move by each player.")

    headers = info["headers"]

    # ---- time control ----
    time_control = parse_time_control(headers.get("TimeControl"))
    if time_control is None and info["clocks"] and info["clocks"][0]:
        time_control = f"{info['clocks'][0]}+0"
        info["notes"].append("Time control guessed from the first clock time.")
    if time_control is None:
        time_control = DEFAULT_TIME_CONTROL
        info["notes"].append("No time control given: rated as 5+0 blitz.")
    info["time_control"] = time_control
    if not info["clocks"]:
        info["clocks"] = [None] * len(info["sans"])
        info["notes"].append("No clock times: time features are filled "
                             "with typical values.")

    # ---- result and how it ended ----
    end_board = info["start"].copy()
    for san in info["sans"]:
        end_board.push_san(san)
    outcome = end_board.outcome(claim_draw=True)
    result = headers.get("Result")
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        result = outcome.result() if outcome else None
    info["result"] = result
    termination_text = (headers.get("Termination") or "").lower()
    on_time = "time" in termination_text and "insufficient" not in termination_text
    info["termination"] = "Time forfeit" if on_time else "Normal"
    if result is None:
        info["notes"].append("Game unfinished: result counted as a draw.")

    info["eco"] = headers.get("ECO", "?")
    info["first_side"] = 0 if info["start"].turn == chess.WHITE else 1
    return info
