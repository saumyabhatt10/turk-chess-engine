"""
Live Elo board: two people play on one computer and the trained model
estimates both players' ratings after every move.

How a move becomes a rating estimate:
  1. The move is played on the board, the clock is recorded.
  2. Stockfish (in a background thread, so the board never freezes)
     evaluates the new position -> eval in centipawns, like lichess's
     [%eval] tags in the training data.
  3. The move gets lichess's annotation (?!, ?, ??) from the eval drop.
  4. features.player_rows() turns the game so far into the SAME
     features the model was trained on, and the gradient-boosting model
     for that speed (bullet / blitz / rapid) predicts both ratings.

Controls: click a piece, then click its destination (promotion always
makes a queen). The start screen also has "Review a pasted game"
(see review.py). E = show/hide the Elo estimates, R = resign side to
move, N = new game, Esc = quit.

Piece images: put 12 PNGs in assets/pieces/ named wK wQ wR wB wN wP
bK bQ bR bB bN bP (.png). Without them, pieces are drawn as letters.
"""

import queue
import threading
from pathlib import Path

import chess
import chess.engine
import pygame

import features
import predictor
import train

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
PIECE_DIR = PROJECT_DIR / "assets" / "pieces"
# Stockfish: the copy in the project's stockfish/ folder, or the older
# one in Documents\stockfish if that's where it is.
STOCKFISH_PATH = next(
    (path for path in (
        PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
        Path.home() / "Documents" / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
    ) if path.exists()),
    PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
)

# Stockfish search depth per position. Higher = closer to lichess's
# analysis but slower.
ANALYSIS_DEPTH = 16

# The model was trained on games of at least 20 half-moves, so earlier
# estimates are shown as "early".
RELIABLE_PLIES = 20

SQUARE = 80
BOARD_SIZE = SQUARE * 8
PANEL_WIDTH = 380
WINDOW = (BOARD_SIZE + PANEL_WIDTH, BOARD_SIZE)
FPS = 30

LIGHT = (238, 238, 210)
DARK = (118, 150, 86)
SELECTED = (246, 246, 105)
LEGAL_DOT = (60, 60, 60)
LAST_MOVE = (205, 210, 106)
PANEL_BG = (38, 36, 33)
TEXT = (230, 230, 230)
MUTED = (150, 150, 150)
ACCENT = (129, 182, 76)
WARNING = (220, 90, 80)
BUTTON = (70, 68, 64)

TIME_CONTROLS = list(train.SPEEDS)  # 60+0, 180+0, 180+2, 300+0, 600+0


# ============================================================
# Stockfish in a background thread
# ============================================================


class Analyzer:
    """Evaluates positions one by one without blocking the window."""

    def __init__(self, path, depth):
        self.engine = chess.engine.SimpleEngine.popen_uci(str(path))
        self.depth = depth
        self.jobs = queue.Queue()
        self.results = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, game_number, ply, board):
        self.jobs.put((game_number, ply, board.copy()))

    def _work(self):
        while True:
            game_number, ply, board = self.jobs.get()
            info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
            # From White's view; a forced mate becomes a huge number,
            # then everything is capped like the training data (+-1000).
            cp = info["score"].white().score(mate_score=100_000)
            cp = max(-features.EVAL_CAP, min(features.EVAL_CAP, cp))
            self.results.put((game_number, ply, cp))

    def close(self):
        self.engine.quit()


# ============================================================
# Rating model (lives in predictor.py, shared with the website)
# ============================================================

EloModel = predictor.EloModel
speed_of = predictor.speed_of


# ============================================================
# Game state
# ============================================================


class Game:
    def __init__(self, time_control, number):
        self.number = number
        self.time_control = time_control
        base, self.increment = map(int, time_control.split("+"))
        self.board = chess.Board()
        self.clock = {chess.WHITE: float(base), chess.BLACK: float(base)}
        self.sans = []       # SAN of each half-move
        self.clocks = []     # clock (whole seconds) after each half-move
        self.evals = []      # eval after each half-move, None = pending
        self.result = None
        self.termination = None
        self.reason = ""
        self.history = []    # (plies, white_elo, black_elo) for the graph
        self.estimate = None
        self.needs_update = False

    def tick(self, seconds):
        if self.result or len(self.sans) < 2:
            return  # like lichess: clocks start after both first moves
        side = self.board.turn
        self.clock[side] -= seconds
        if self.clock[side] <= 0:
            self.clock[side] = 0
            self.finish("0-1" if side == chess.WHITE else "1-0",
                        "Time forfeit", "on time")

    def play(self, move):
        side = self.board.turn
        self.sans.append(self.board.san(move))
        self.board.push(move)
        self.clock[side] += self.increment
        self.clocks.append(int(self.clock[side]))
        self.evals.append(None)

        outcome = self.board.outcome(claim_draw=True)
        if outcome:
            reason = outcome.termination.name.lower().replace("_", " ")
            self.finish(outcome.result(), "Normal", reason)

    def finish(self, result, termination, reason):
        self.result, self.termination, self.reason = result, termination, reason
        self.needs_update = True  # the result changes the score features

    def analysed_moves(self):
        """
        Moves in the format features.parse_moves() produces:
        (san with annotation glyph, eval, clock). Only the moves up to the
        first one still waiting for Stockfish are included.
        """
        return features.annotated_moves(self.sans, self.evals, self.clocks)


# ============================================================
# Drawing
# ============================================================


def load_piece_images():
    images = {}
    for color in "wb":
        for piece in "KQRBNP":
            path = PIECE_DIR / f"{color}{piece}.png"
            if path.exists():
                image = pygame.image.load(str(path)).convert_alpha()
                images[color + piece] = pygame.transform.smoothscale(
                    image, (SQUARE, SQUARE)
                )
    return images


def square_at(position):
    x, y = position
    if x >= BOARD_SIZE:
        return None
    return chess.square(x // SQUARE, 7 - y // SQUARE)


def square_rect(square):
    return pygame.Rect(
        chess.square_file(square) * SQUARE,
        (7 - chess.square_rank(square)) * SQUARE,
        SQUARE, SQUARE,
    )


def format_clock(seconds):
    seconds = max(0, seconds)
    if seconds < 20:
        return f"{int(seconds // 60)}:{seconds % 60:04.1f}"
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def draw_board(screen, board, selected, images, fonts):
    last = board.peek() if board.move_stack else None

    for square in chess.SQUARES:
        rect = square_rect(square)
        light = (chess.square_file(square) + chess.square_rank(square)) % 2
        color = LIGHT if light else DARK
        if last and square in (last.from_square, last.to_square):
            color = LAST_MOVE
        if square == selected:
            color = SELECTED
        pygame.draw.rect(screen, color, rect)

        piece = board.piece_at(square)
        if piece:
            key = ("w" if piece.color else "b") + piece.symbol().upper()
            if key in images:
                screen.blit(images[key], rect)
            else:
                # Placeholder until piece images are added: a letter
                # with an outline so it shows on light and dark squares.
                fill = (255, 255, 255) if piece.color else (20, 20, 20)
                edge = (20, 20, 20) if piece.color else (255, 255, 255)
                symbol = piece.symbol().upper()
                outline = fonts["piece"].render(symbol, True, edge)
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    screen.blit(outline, outline.get_rect(
                        center=(rect.centerx + dx, rect.centery + dy)))
                letter = fonts["piece"].render(symbol, True, fill)
                screen.blit(letter, letter.get_rect(center=rect.center))

    if selected is not None:
        for move in board.legal_moves:
            if move.from_square == selected:
                pygame.draw.circle(
                    screen, LEGAL_DOT, square_rect(move.to_square).center, 10
                )


def draw_graph(screen, rect, history, font):
    """Both players' estimates over the course of the game."""
    pygame.draw.rect(screen, (28, 27, 25), rect)
    for label, y in (("3000", rect.top + 2), ("400", rect.bottom - 16)):
        screen.blit(font.render(label, True, MUTED), (rect.right - 34, y))
    screen.blit(font.render("White", True, (240, 240, 240)), (rect.left + 6, rect.top + 2))
    screen.blit(font.render("Black", True, (120, 120, 120)), (rect.left + 56, rect.top + 2))
    if len(history) < 2:
        return
    low, high = 400, 3000
    max_ply = max(history[-1][0], 20)

    def point(ply, elo):
        x = rect.left + 6 + (rect.width - 12) * ply / max_ply
        y = rect.bottom - 6 - (rect.height - 12) * (min(max(elo, low), high) - low) / (high - low)
        return (x, y)

    for index, color in ((1, (240, 240, 240)), (2, (120, 120, 120))):
        points = [point(h[0], h[index]) for h in history]
        pygame.draw.lines(screen, color, False, points, 2)


TOGGLE_BUTTON = pygame.Rect(BOARD_SIZE + 20, BOARD_SIZE - 80, 170, 34)


def draw_panel(screen, game, fonts, analysing, show_elo):
    """
    show_elo=False hides every estimate during play (so players are not
    influenced). Everything is revealed once the game is over.
    """
    show = show_elo or game.result is not None
    panel = pygame.Rect(BOARD_SIZE, 0, PANEL_WIDTH, BOARD_SIZE)
    pygame.draw.rect(screen, PANEL_BG, panel)
    x = BOARD_SIZE + 20

    def text(string, position, font="body", color=TEXT):
        screen.blit(fonts[font].render(string, True, color), position)

    text(f"Time control {game.time_control}  ({train.SPEEDS[game.time_control]})",
         (x, 16), "small", MUTED)

    estimate = game.estimate
    for row_y, side, name in ((60, chess.BLACK, "Black"), (330, chess.WHITE, "White")):
        to_move = game.board.turn == side and not game.result
        text(name, (x, row_y), "title", ACCENT if to_move else TEXT)
        clock_color = WARNING if game.clock[side] < 20 else TEXT
        text(format_clock(game.clock[side]), (x + 200, row_y), "title", clock_color)

        if not show:
            text("Estimated Elo  hidden", (x, row_y + 44), "big", MUTED)
        elif estimate:
            elo = estimate[1] if side == chess.BLACK else estimate[0]
            row = estimate[3] if side == chess.BLACK else estimate[2]
            text(f"Estimated Elo  {elo}", (x, row_y + 44), "big")
            accuracy = row["accuracy"]
            acpl = row["acpl"]
            if accuracy == accuracy:  # not NaN
                text(f"Accuracy {accuracy:.0f}%   ACPL {acpl:.0f}",
                     (x, row_y + 86), "small", MUTED)
            text(f"Blunders {round(row['blunder_rate'] * row['moves'])}   "
                 f"Mistakes {round(row['mistake_rate'] * row['moves'])}",
                 (x, row_y + 108), "small", MUTED)
        else:
            text("Estimated Elo  -", (x, row_y + 44), "big", MUTED)

    plies = estimate[4] if estimate else 0
    if game.result:
        status = f"{game.result}  ({game.reason})"
    elif plies < RELIABLE_PLIES:
        status = f"Early estimate ({plies}/{RELIABLE_PLIES} half-moves)"
    else:
        status = "Estimating live"
    if analysing:
        status += "  - analysing..."
    if not show:
        status = "Elo estimates hidden until the game ends"
    text(status, (x, 210), "small", ACCENT if game.result else MUTED)

    if show:
        draw_graph(screen, pygame.Rect(x, 236, PANEL_WIDTH - 40, 80),
                   game.history, fonts["small"])

    if not game.result:
        pygame.draw.rect(screen, BUTTON, TOGGLE_BUTTON, border_radius=6)
        label = fonts["small"].render(
            "Hide Elo (E)" if show_elo else "Show Elo (E)", True, TEXT)
        screen.blit(label, label.get_rect(center=TOGGLE_BUTTON.center))
    text("E show/hide Elo   R resign   N new game   Esc quit",
         (x, BOARD_SIZE - 30), "small", MUTED)


def choose_time_control(screen, fonts, clock, show_extra_modes=True):
    """
    Start screen: one button per time control the model knows, plus
    (when `show_extra_modes`) "Review a pasted game" and "Play vs
    Turk". Returns a time control, "review", "turk", or None.

    `show_extra_modes=False` is used for the *second* time this
    screen is shown inside the "Play vs Turk" flow (vs_turk.py), once
    the user has already chosen that mode and just needs to pick a
    real time control -- showing "Play vs Turk" again there would
    look like the first click did nothing, since the two screens
    would otherwise be identical.
    """
    options = list(TIME_CONTROLS)
    if show_extra_modes:
        options += ["review", "turk"]

    buttons = []
    for i, tc in enumerate(options):
        rect = pygame.Rect(0, 0, 300, 56)
        rect.center = (WINDOW[0] // 2, 180 + i * 68)
        buttons.append((rect, tc))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                return None
            if event.type == pygame.MOUSEBUTTONDOWN:
                for rect, tc in buttons:
                    if rect.collidepoint(event.pos):
                        return tc

        screen.fill(PANEL_BG)
        title = fonts["title"].render("Choose a time control", True, TEXT)
        screen.blit(title, title.get_rect(center=(WINDOW[0] // 2, 110)))
        for rect, tc in buttons:
            pygame.draw.rect(screen, BUTTON, rect, border_radius=8)
            if tc == "review":
                caption = "Review a pasted game"
            elif tc == "turk":
                caption = "Play vs Turk"
            else:
                caption = f"{tc}   {train.SPEEDS[tc]}"
            label = fonts["big"].render(caption, True, TEXT)
            screen.blit(label, label.get_rect(center=rect.center))
        pygame.display.flip()
        clock.tick(FPS)


# ============================================================
# Main loop
# ============================================================


def start_menu(screen, fonts, clock, images, analyzer, model):
    """Shows the start screen until a time control is picked (None = quit)."""
    import review  # imported here: review.py itself imports this file
    import vs_turk  # same reason

    while True:
        choice = choose_time_control(screen, fonts, clock)
        if choice == "review":
            if not review.run(screen, fonts, clock, images, analyzer, model):
                return None
            continue
        if choice == "turk":
            if not vs_turk.run(screen, fonts, clock, images, analyzer, model):
                return None
            continue
        return choice


def main():
    pygame.init()
    screen = pygame.display.set_mode(WINDOW)
    pygame.display.set_caption("Live Elo board")
    fonts = {
        "piece": pygame.font.SysFont("arial", 44, bold=True),
        "title": pygame.font.SysFont("arial", 30, bold=True),
        "big": pygame.font.SysFont("arial", 24),
        "body": pygame.font.SysFont("arial", 20),
        "small": pygame.font.SysFont("arial", 16),
    }
    clock = pygame.time.Clock()
    images = load_piece_images()

    if not STOCKFISH_PATH.exists():
        raise SystemExit(f"Stockfish not found at {STOCKFISH_PATH}. "
                         "Set STOCKFISH_PATH at the top of live_board.py.")
    analyzer = Analyzer(STOCKFISH_PATH, ANALYSIS_DEPTH)
    model = EloModel()

    game_number = 0
    time_control = start_menu(screen, fonts, clock, images, analyzer, model)
    if time_control is None:
        analyzer.close()
        return
    game = Game(time_control, game_number)
    selected = None
    pending = 0  # positions sent to Stockfish and not back yet
    show_elo = True

    running = True
    while running:
        seconds = clock.tick(FPS) / 1000
        game.tick(seconds)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_e:
                    show_elo = not show_elo
                elif event.key == pygame.K_r and not game.result and game.sans:
                    loser = game.board.turn
                    game.finish("0-1" if loser == chess.WHITE else "1-0",
                                "Normal", "resignation")
                elif event.key == pygame.K_n:
                    time_control = start_menu(screen, fonts, clock, images,
                                              analyzer, model)
                    if time_control is None:
                        running = False
                        break
                    game_number += 1
                    game = Game(time_control, game_number)
                    selected = None
                    pending = 0
            elif (event.type == pygame.MOUSEBUTTONDOWN
                  and TOGGLE_BUTTON.collidepoint(event.pos)):
                show_elo = not show_elo
            elif event.type == pygame.MOUSEBUTTONDOWN and not game.result:
                square = square_at(event.pos)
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

        # Collect Stockfish results and update the estimate.
        while not analyzer.results.empty():
            number, ply, cp = analyzer.results.get()
            if number != game.number:
                continue  # left over from an earlier game or a review
            pending -= 1
            if number == game.number:
                game.evals[ply] = cp
                game.needs_update = True

        if game.needs_update:
            game.needs_update = False
            moves = game.analysed_moves()
            # Wait until both players have made a move, so each has features.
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

        draw_board(screen, game.board, selected, images, fonts)
        draw_panel(screen, game, fonts, analysing=pending > 0, show_elo=show_elo)
        pygame.display.flip()

    analyzer.close()
    pygame.quit()


if __name__ == "__main__":
    main()
