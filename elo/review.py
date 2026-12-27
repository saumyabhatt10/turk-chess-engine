"""
Review a pasted game: paste (or drop a file with) a finished game and
the model estimates both players' ratings.

Accepted input:
  - PGN, e.g. exported from lichess or chess.com. Clock times ([%clk])
    and headers (TimeControl, Result, Termination, ECO, player ratings,
    FEN) are used when present.
  - A plain move list:  1. e4 e5 2. Nf3 Nc6 ...   or   e4 e5 Nf3 Nc6
  - UCI moves:          e2e4 e7e5 g1f3 b8c6
  - A FEN on the first line followed by the moves played from it.

A FEN on its own is a single position with no moves, so there is
nothing to judge a player on; the screen says so.

Opened from the live board's start screen ("Review a pasted game").
Controls: Ctrl+V paste, or drop a .pgn/.txt file on the window,
Left/Right step through the moves, Home/End jump, Esc back.
"""

import chess
import pygame

import features
import live_board as board_ui
# Parsing the pasted text lives in game_text.py (shared with the website).
from game_text import parse_game_text


# ============================================================
# Analysis
# ============================================================


def read_clipboard():
    try:
        return pygame.scrap.get_text() or ""
    except (pygame.error, AttributeError):
        return ""


def analyse(info, analyzer, model, screen, fonts, clock, review_id):
    """
    Stockfish evaluates the start position and the position after every
    move (with a progress bar), then the model rates both players after
    every move. Returns False if the user pressed Esc.
    """
    board = info["start"].copy()
    analyzer.submit(review_id, -1, board)  # -1 = position before move 1
    for ply, san in enumerate(info["sans"]):
        board.push_san(san)
        analyzer.submit(review_id, ply, board)

    total = len(info["sans"]) + 1
    evals = [None] * len(info["sans"])
    start_eval = None
    received = 0
    while received < total:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return False
        while not analyzer.results.empty():
            number, ply, cp = analyzer.results.get()
            if number != review_id:
                continue
            received += 1
            if ply == -1:
                start_eval = cp
            else:
                evals[ply] = cp

        screen.fill(board_ui.PANEL_BG)
        message = fonts["big"].render(
            f"Analysing with Stockfish: {received}/{total} positions",
            True, board_ui.TEXT)
        screen.blit(message, message.get_rect(center=(board_ui.WINDOW[0] // 2, 280)))
        bar = pygame.Rect(0, 0, 500, 16)
        bar.center = (board_ui.WINDOW[0] // 2, 320)
        pygame.draw.rect(screen, board_ui.BUTTON, bar, border_radius=8)
        done = bar.copy()
        done.width = int(bar.width * received / total)
        pygame.draw.rect(screen, board_ui.ACCENT, done, border_radius=8)
        pygame.display.flip()
        clock.tick(board_ui.FPS)

    # A normal game's start is ~+0.20; keep the training convention.
    if info["start"].fen() == chess.STARTING_FEN:
        start_eval = 20
    moves = features.annotated_moves(
        info["sans"], evals, info["clocks"], start_eval, info["first_side"]
    )
    info["moves"] = moves
    info["start_eval"] = start_eval

    # Estimate after every move (for the graph), then the final one with
    # the real result.
    history = []
    for n in range(2, len(moves) + 1):
        final = n == len(moves)
        white, black, *_ = model.predict(
            moves[:n], info["time_control"],
            info["result"] if final else None,
            info["termination"] if final else None,
            info["eco"], start_eval, info["first_side"],
        )
        history.append((n, white, black))
    info["history"] = history
    info["final"] = model.predict(
        moves, info["time_control"], info["result"], info["termination"],
        info["eco"], start_eval, info["first_side"],
    )
    return True


# ============================================================
# Screens
# ============================================================


def draw_input_screen(screen, fonts, error):
    screen.fill(board_ui.PANEL_BG)
    lines = [
        ("Review a pasted game", "title", board_ui.TEXT),
        ("", "body", board_ui.TEXT),
        ("Copy a game, then press Ctrl+V here", "big", board_ui.TEXT),
        ("(or drag a .pgn / .txt file onto this window)", "body", board_ui.MUTED),
        ("", "body", board_ui.TEXT),
        ("Accepted:", "body", board_ui.TEXT),
        ("PGN from lichess, chess.com or anywhere else", "body", board_ui.MUTED),
        ("Move list:  1. e4 e5 2. Nf3 Nc6 ...", "body", board_ui.MUTED),
        ("UCI moves:  e2e4 e7e5 g1f3 ...", "body", board_ui.MUTED),
        ("FEN on the first line, then the moves played from it", "body", board_ui.MUTED),
        ("", "body", board_ui.TEXT),
        ("Esc  back", "small", board_ui.MUTED),
    ]
    y = 90
    for string, font, color in lines:
        surface = fonts[font].render(string, True, color)
        screen.blit(surface, surface.get_rect(center=(board_ui.WINDOW[0] // 2, y)))
        y += 38
    if error:
        for i, part in enumerate(wrap(error, fonts["body"], 760)):
            surface = fonts["body"].render(part, True, board_ui.WARNING)
            screen.blit(surface, surface.get_rect(
                center=(board_ui.WINDOW[0] // 2, y + 10 + i * 26)))


def wrap(string, font, width):
    lines, line = [], ""
    for word in string.split():
        candidate = (line + " " + word).strip()
        if font.size(candidate)[0] > width and line:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line]


def draw_report(screen, info, ply, images, fonts):
    """Board at the chosen move + the rating report."""
    board = info["start"].copy()
    for san in info["sans"][:ply]:
        board.push_san(san)
    board_ui.draw_board(screen, board, None, images, fonts)

    panel = pygame.Rect(board_ui.BOARD_SIZE, 0, board_ui.PANEL_WIDTH, board_ui.BOARD_SIZE)
    pygame.draw.rect(screen, board_ui.PANEL_BG, panel)
    x = board_ui.BOARD_SIZE + 20

    def text(string, y, font="body", color=board_ui.TEXT, dx=0):
        screen.blit(fonts[font].render(string, True, color), (x + dx, y))

    headers = info["headers"]
    white_elo, black_elo, white_row, black_row = info["final"]
    text(f"Time control {info['time_control']}  ({board_ui.speed_of(info['time_control'])})"
         f"   Result {info['result'] or 'unfinished'}", 14, "small", board_ui.MUTED)

    for y, name, elo, row, actual in (
        (44, headers.get("White", "White"), white_elo, white_row, headers.get("WhiteElo")),
        (194, headers.get("Black", "Black"), black_elo, black_row, headers.get("BlackElo")),
    ):
        text(name[:24], y, "title")
        text(f"Estimated Elo  {elo}", y + 40, "big")
        if actual and actual.isdigit():
            text(f"(actual {actual})", y + 44, "body", board_ui.MUTED, dx=230)
        if row["accuracy"] == row["accuracy"]:
            text(f"Accuracy {row['accuracy']:.0f}%   ACPL {row['acpl']:.0f}",
                 y + 76, "small", board_ui.MUTED)
        moves = row["moves"]
        text(f"Inaccuracies {round(row['inaccuracy_rate'] * moves)}   "
             f"Mistakes {round(row['mistake_rate'] * moves)}   "
             f"Blunders {round(row['blunder_rate'] * moves)}",
             y + 98, "small", board_ui.MUTED)

    graph = pygame.Rect(x, 330, board_ui.PANEL_WIDTH - 40, 90)
    board_ui.draw_graph(screen, graph, info["history"], fonts["small"])
    if info["moves"]:
        # Marker for the move currently shown on the board.
        mx = graph.left + 6 + (graph.width - 12) * ply / max(len(info["moves"]), 20)
        pygame.draw.line(screen, board_ui.ACCENT, (mx, graph.top), (mx, graph.bottom), 1)

    if ply == 0:
        text("Start position", 434, "body")
    else:
        san, eval_cp, _ = info["moves"][ply - 1]
        number = (ply - 1 + info["first_side"]) // 2 + 1
        dots = "." if (ply - 1 + info["first_side"]) % 2 == 0 else "..."
        text(f"{number}{dots} {san}    eval {eval_cp / 100:+.2f}", 434, "body")

    y = 470
    for note in info["notes"]:
        for part in wrap(note, fonts["small"], board_ui.PANEL_WIDTH - 40):
            text(part, y, "small", board_ui.WARNING)
            y += 20
    text("Left/Right step   Home/End jump", board_ui.BOARD_SIZE - 52, "small", board_ui.MUTED)
    text("Ctrl+V paste another game   Esc back", board_ui.BOARD_SIZE - 30, "small", board_ui.MUTED)


def run(screen, fonts, clock, images, analyzer, model):
    """The review screen. Returns False if the window was closed."""
    # Holding an arrow key keeps stepping: first repeat after 300 ms,
    # then every 50 ms. Turned off again when leaving, so keys like
    # E or R on the live board don't repeat.
    pygame.key.set_repeat(300, 50)
    try:
        return review_loop(screen, fonts, clock, images, analyzer, model)
    finally:
        pygame.key.set_repeat()


def review_loop(screen, fonts, clock, images, analyzer, model):
    try:
        pygame.scrap.init()
    except (pygame.error, AttributeError):
        pass

    info, error, ply = None, "", 0
    review_id = 0

    while True:
        pasted = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return True
                if event.key == pygame.K_v and event.mod & pygame.KMOD_CTRL:
                    pasted = read_clipboard()
                elif info and event.key == pygame.K_RIGHT:
                    ply = min(ply + 1, len(info["moves"]))
                elif info and event.key == pygame.K_LEFT:
                    ply = max(ply - 1, 0)
                elif info and event.key == pygame.K_HOME:
                    ply = 0
                elif info and event.key == pygame.K_END:
                    ply = len(info["moves"])
            if event.type == pygame.DROPFILE:
                try:
                    with open(event.file, encoding="utf-8", errors="replace") as f:
                        pasted = f.read()
                except OSError as exc:
                    error = f"Could not open the file: {exc}"

        if pasted is not None:
            try:
                candidate = parse_game_text(pasted)
                review_id += 1
                if not analyse(candidate, analyzer, model, screen, fonts,
                               clock, f"review-{review_id}"):
                    return True
                info, error = candidate, ""
                ply = len(info["moves"])
            except ValueError as exc:
                info, error = None, str(exc)

        if info:
            draw_report(screen, info, ply, images, fonts)
        else:
            draw_input_screen(screen, fonts, error)
        pygame.display.flip()
        clock.tick(board_ui.FPS)
