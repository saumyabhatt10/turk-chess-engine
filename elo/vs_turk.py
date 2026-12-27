"""
Play against Turk (the FAI engine, built in engine/) on the live Elo
board.

Turk's moves are applied to the exact same Game object a mouse click
would produce, so they get analysed and rated exactly like a human's:
Stockfish keeps judging every move (the Elo model was trained on
Stockfish evals -- using Turk's own evaluation there would change
what ACPL means and make the estimate wrong, see ENGINE_PLAN.md).
Turk only chooses which move to play; it never touches the rating.

Turk thinks in a background thread (`TurkWorker`, the same idea as
`live_board.Analyzer` for Stockfish), so the window never freezes
while it searches.

Opened from the live board's start screen ("Play vs Turk"). Controls:
same as the live board (E show/hide Elo, R resign, N new game/setup,
Esc back to the start screen).
"""

import itertools
import queue
import sys
import threading
from pathlib import Path

import chess
import pygame

import live_board as board_ui

# engine/ is a sibling of elo/, not a package elo/ scripts normally see
# -- add it to sys.path the same way live_board.py finds its own
# PROJECT_DIR-relative folders.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
import search as turk_search  # noqa: E402  (must follow the sys.path tweak above)
from hashing import TranspositionTable  # noqa: E402

# Levels are labelled by how long Turk thinks, not by an Elo rating.
# ENGINE_PLAN.md's "strength dial" idea calibrates each level against
# Stockfish and against our own Elo predictor (engine/matches.py's
# job); until that calibration exists, claiming a specific Elo per
# level here would be a number we haven't actually measured.
LEVELS = [
    ("Level 1 - fast (~0.1s/move)", 0.1),
    ("Level 2 - casual (~0.5s/move)", 0.5),
    ("Level 3 - club (~1.5s/move)", 1.5),
    ("Level 4 - serious (~3s/move)", 3.0),
]

_game_counter = itertools.count()


# ============================================================
# Turk in a background thread
# ============================================================

class TurkWorker:
    """Picks Turk's moves without blocking the window, like Analyzer does."""

    def __init__(self, time_budget_seconds):
        self.time_budget = time_budget_seconds
        # One transposition table for the whole game: positions a few
        # plies deep recur from one of Turk's moves to the next, so
        # the table keeps paying off move after move, not just within
        # a single search (see engine/METHODOLOGY.md Step 8).
        self.tt = TranspositionTable()
        self.jobs = queue.Queue()
        self.results = queue.Queue()
        self.thinking = False
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, game_number, board, clock_seconds=None, increment=0):
        self.thinking = True
        self.jobs.put((game_number, board.copy(), clock_seconds, increment))

    def _work(self):
        while True:
            game_number, board, clock_seconds, increment = self.jobs.get()
            # The level is the most Turk may think; with little time
            # left on its clock it thinks less (engine/search.py Step 10).
            budget = turk_search.time_budget(self.time_budget, clock_seconds, increment)
            move, score, nodes, depth, stats, _ = turk_search.iterative_deepening_tt_root(
                board, budget, self.tt, stop_mid_depth=True
            )
            self.results.put((game_number, move, depth))
            self.thinking = False


# ============================================================
# Setup screens: side, then level
# ============================================================

def _button_screen(screen, fonts, clock, title_text, options):
    """
    Shows one button per (label, value) in `options`, stacked and
    centred, with `title_text` above them. Returns the chosen value,
    or None if the window was closed or Esc was pressed.
    """
    buttons = []
    for i, (label, value) in enumerate(options):
        rect = pygame.Rect(0, 0, 340, 56)
        rect.center = (board_ui.WINDOW[0] // 2, 160 + i * 68)
        buttons.append((rect, label, value))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return None
            if event.type == pygame.MOUSEBUTTONDOWN:
                for rect, label, value in buttons:
                    if rect.collidepoint(event.pos):
                        return value

        screen.fill(board_ui.PANEL_BG)
        title = fonts["title"].render(title_text, True, board_ui.TEXT)
        screen.blit(title, title.get_rect(center=(board_ui.WINDOW[0] // 2, 100)))
        for rect, label, value in buttons:
            pygame.draw.rect(screen, board_ui.BUTTON, rect, border_radius=8)
            text = fonts["big"].render(label, True, board_ui.TEXT)
            screen.blit(text, text.get_rect(center=rect.center))
        pygame.display.flip()
        clock.tick(board_ui.FPS)


def choose_options(screen, fonts, clock):
    """Picks a side then a level. Returns (human_color, label, seconds), or None."""
    human_color = _button_screen(
        screen, fonts, clock, "Play vs Turk - choose a side",
        [("Play as White", chess.WHITE), ("Play as Black", chess.BLACK)],
    )
    if human_color is None:
        return None

    level = _button_screen(
        screen, fonts, clock, "Choose Turk's level",
        [(label, (label, seconds)) for label, seconds in LEVELS],
    )
    if level is None:
        return None
    label, seconds = level
    return human_color, label, seconds


# ============================================================
# Entry point from the start screen
# ============================================================

def run(screen, fonts, clock, images, analyzer, model):
    """
    The "Play vs Turk" flow: pick a time control (reusing the live
    board's own chooser, since the Elo model needs a speed category
    the same way a human-vs-human game does), then a side and a
    level, then play. Returns False only if the window was closed.
    """
    # `show_extra_modes=False`: this screen is only for picking a real
    # time control here, not for choosing the mode again -- showing
    # "Review a pasted game" / "Play vs Turk" a second time would look
    # exactly like the first click did nothing.
    time_control = board_ui.choose_time_control(screen, fonts, clock, show_extra_modes=False)
    if time_control is None:
        return False

    options = choose_options(screen, fonts, clock)
    if options is None:
        return True
    human_color, level_label, level_seconds = options

    return play_loop(screen, fonts, clock, images, analyzer, model,
                      time_control, human_color, level_label, level_seconds)


def play_loop(screen, fonts, clock, images, analyzer, model,
              time_control, human_color, level_label, level_seconds):
    game_number = f"turk-{next(_game_counter)}"
    game = board_ui.Game(time_control, game_number)
    turk = TurkWorker(level_seconds)
    turk_color = not human_color
    selected = None
    pending = 0
    show_elo = True
    turk_move_requested = False

    while True:
        seconds = clock.tick(board_ui.FPS) / 1000
        game.tick(seconds)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return True
                elif event.key == pygame.K_e:
                    show_elo = not show_elo
                elif event.key == pygame.K_r and not game.result and game.sans:
                    loser = game.board.turn
                    game.finish("0-1" if loser == chess.WHITE else "1-0",
                                "Normal", "resignation")
                elif event.key == pygame.K_n:
                    # Back to picking a side/level, rather than
                    # silently repeating the same setup -- changing
                    # colour or level between games is one extra click.
                    return True
            elif (event.type == pygame.MOUSEBUTTONDOWN
                  and board_ui.TOGGLE_BUTTON.collidepoint(event.pos)):
                show_elo = not show_elo
            elif (event.type == pygame.MOUSEBUTTONDOWN and not game.result
                  and game.board.turn == human_color):
                square = board_ui.square_at(event.pos)
                if square is None:
                    continue
                piece = game.board.piece_at(square)
                if selected is None:
                    if piece and piece.color == game.board.turn:
                        selected = square
                else:
                    move = chess.Move(selected, square)
                    if (game.board.piece_type_at(selected) == chess.PAWN
                            and chess.square_rank(square) in (0, 7)):
                        move.promotion = chess.QUEEN
                    if move in game.board.legal_moves:
                        game.play(move)
                        analyzer.submit(game.number, len(game.sans) - 1, game.board)
                        pending += 1
                        selected = None
                    elif piece and piece.color == game.board.turn:
                        selected = square
                    else:
                        selected = None

        # Turk's turn: ask the background worker for a move once per
        # position, then wait for it to come back.
        if not game.result and game.board.turn == turk_color and not turk_move_requested:
            turk.submit(game.number, game.board, game.clock[turk_color], game.increment)
            turk_move_requested = True

        while not turk.results.empty():
            number, move, depth = turk.results.get()
            if number == game.number and not game.result and move is not None:
                game.play(move)
                analyzer.submit(game.number, len(game.sans) - 1, game.board)
                pending += 1
                turk_move_requested = False

        # Collect Stockfish results and update the estimate -- the
        # same logic live_board.main() runs for a human-vs-human game,
        # since this is the identical Game/Analyzer/model combination.
        while not analyzer.results.empty():
            number, ply, cp = analyzer.results.get()
            if number != game.number:
                continue
            pending -= 1
            game.evals[ply] = cp
            game.needs_update = True

        if game.needs_update:
            game.needs_update = False
            moves = game.analysed_moves()
            if len(moves) >= 2:
                done = len(moves) == len(game.sans)
                result = game.result if done else None
                termination = game.termination if done else None
                white, black, white_row, black_row = model.predict(
                    moves, game.time_control, result, termination
                )
                game.estimate = (white, black, white_row, black_row, len(moves))
                if not game.history or game.history[-1][0] != len(moves):
                    game.history.append((len(moves), white, black))

        board_ui.draw_board(screen, game.board, selected, images, fonts)
        board_ui.draw_panel(screen, game, fonts, analysing=pending > 0, show_elo=show_elo)

        status = f"Playing vs Turk ({level_label}) - you are "
        status += "White" if human_color == chess.WHITE else "Black"
        if turk.thinking:
            status += "  -  Turk is thinking..."
        label = fonts["small"].render(status, True, board_ui.ACCENT)
        screen.blit(label, (board_ui.BOARD_SIZE + 20, board_ui.BOARD_SIZE - 54))

        pygame.display.flip()
