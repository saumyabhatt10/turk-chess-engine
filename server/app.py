"""
The website's Python server: a thin layer between the web pages and the
project's AI. Nothing about the AI lives here -- it imports it:

  Turk (the engine)        engine/search.py
  Elo predictor            elo/predictor.py, elo/features.py, models/
  Pasted games             elo/game_text.py (+ Stockfish for missing evals)

It also keeps the games you play (saved_games/) and serves the built
website (web/dist/), so one command runs everything:

    .venv\\Scripts\\python.exe website.py

Endpoints (all JSON):
  POST /api/turk/move       Turk picks a move
  POST /api/elo/predict     both players' ratings for a game so far
  POST /api/elo/pgn         rate a pasted game (PGN, move list, ...)
  GET  /api/games           saved games, newest first
  GET  /api/games/{id}      one saved game
  POST /api/games           save a finished game
"""

import csv
import datetime as dt
import io
import json
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import chess
import chess.engine
import chess.pgn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "elo"))
sys.path.insert(0, str(PROJECT_DIR / "engine"))

import features  # noqa: E402
import game_text  # noqa: E402
import predictor  # noqa: E402
import evaluation as turk_eval  # noqa: E402
import search as turk_search  # noqa: E402
from hashing import TranspositionTable  # noqa: E402

# ============================================================
# Configuration
# ============================================================

GAMES_DIR = PROJECT_DIR / "saved_games"
WEB_DIST = PROJECT_DIR / "web" / "dist"
# Stockfish: the copy in the project's stockfish/ folder, or the older
# one in Documents\stockfish if that's where it is.
STOCKFISH_PATH = next(
    (path for path in (
        PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
        Path.home() / "Documents" / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
    ) if path.exists()),
    PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
)
# Same depth as the pygame live board, so ratings match.
ANALYSIS_DEPTH = 16

# Turk's levels: the most it may think per move (seconds). With little
# time left on its clock it thinks less (engine/search.py, Step 10).
TURK_LEVELS = {1: 0.1, 2: 0.5, 3: 1.5, 4: 3.0}

# The model was trained on games of at least 20 half-moves.
RELIABLE_PLIES = 20

# How many "reasons" to show per player.
TOP_FEATURES = 6

app = FastAPI(title="Turk & Elo predictor")


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """
    The browser may keep the page and API answers, but must check for a
    newer version each time: after a rebuild, an old cached page would
    point at files that no longer exist. (Files under /assets/ have a
    content hash in their name, so those can be cached as they are.)
    """
    response = await call_next(request)
    if not request.url.path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
model = predictor.EloModel()


# ============================================================
# Turk
# ============================================================

# One transposition table per game, kept between Turk's moves (as in
# the pygame version). Only the most recent games are kept.
_tables = OrderedDict()
_tables_lock = threading.Lock()
MAX_TABLES = 8


def _table_for(game_id):
    with _tables_lock:
        if game_id not in _tables:
            _tables[game_id] = TranspositionTable()
            while len(_tables) > MAX_TABLES:
                _tables.popitem(last=False)
        _tables.move_to_end(game_id)
        return _tables[game_id]


class TurkRequest(BaseModel):
    game_id: str
    moves: list[str]                 # UCI moves from the start position
    level: int = 4
    clock_seconds: float | None = None
    increment: float = 0


@app.post("/api/turk/move")
def turk_move(request: TurkRequest):
    board = chess.Board()
    try:
        for uci in request.moves:
            board.push_uci(uci)
    except ValueError:
        raise HTTPException(400, "Illegal move list")
    if board.is_game_over():
        raise HTTPException(400, "The game is already over")

    level_seconds = TURK_LEVELS.get(request.level, TURK_LEVELS[4])
    budget = turk_search.time_budget(level_seconds, request.clock_seconds,
                                     request.increment)
    start = time.perf_counter()
    move, score, nodes, depth, _, _ = turk_search.iterative_deepening_tt_root(
        board, budget, _table_for(request.game_id), stop_mid_depth=True
    )
    return {
        "move": move.uci(),
        "san": board.san(move),
        "score": score,             # Turk's own evaluation, White's view
        "depth": depth,
        "nodes": nodes,
        "seconds": round(time.perf_counter() - start, 3),
        "budget": round(budget, 3),
    }


# ============================================================
# Stockfish as an opponent (Turk vs Stockfish arena)
# ============================================================
# Separate from the analysis Stockfish below: one process per arena
# game, each set to its own strength. Only the few most recent games
# keep their process.

_opponents = OrderedDict()
_opponents_lock = threading.Lock()
MAX_OPPONENTS = 3


def _opponent_for(game_id):
    with _opponents_lock:
        if game_id not in _opponents:
            if not STOCKFISH_PATH.exists():
                raise HTTPException(500, f"Stockfish not found at {STOCKFISH_PATH}")
            _opponents[game_id] = (chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH)),
                                   threading.Lock())
            while len(_opponents) > MAX_OPPONENTS:
                old, _ = _opponents.popitem(last=False)[1]
                old.quit()
        _opponents.move_to_end(game_id)
        return _opponents[game_id]


class StockfishRequest(BaseModel):
    game_id: str
    moves: list[str]                 # UCI moves from the start position
    elo: int | None = None           # 1320-3190: UCI_LimitStrength + UCI_Elo (calibrated)
    skill: int | None = None         # 0-20: Skill Level (not calibrated to Elo)
    white_clock: float | None = None # seconds left; Stockfish manages its own time
    black_clock: float | None = None
    increment: float = 0
    movetime: float | None = None    # or a fixed time per move (seconds)


@app.post("/api/stockfish/move")
def stockfish_move(request: StockfishRequest):
    board = chess.Board()
    try:
        for uci in request.moves:
            board.push_uci(uci)
    except ValueError:
        raise HTTPException(400, "Illegal move list")
    if board.is_game_over():
        raise HTTPException(400, "The game is already over")

    if request.elo is not None:
        options = {"UCI_LimitStrength": True, "Skill Level": 20,
                   "UCI_Elo": max(1320, min(3190, request.elo))}
    elif request.skill is not None:
        options = {"UCI_LimitStrength": False, "Skill Level": max(0, min(20, request.skill))}
    else:
        options = {"UCI_LimitStrength": False, "Skill Level": 20}

    if request.movetime is not None:
        seconds = request.movetime
    else:
        # The same budget rule Turk uses (engine/search.py time_budget,
        # capped like Turk's top level), so both sides get equal time.
        clock = request.white_clock if board.turn == chess.WHITE else request.black_clock
        seconds = turk_search.time_budget(TURK_LEVELS[4], clock, request.increment)
    limit = chess.engine.Limit(time=seconds)

    engine, lock = _opponent_for(request.game_id)
    with lock:
        engine.configure(options)
        start = time.perf_counter()
        result = engine.play(board, limit, info=chess.engine.INFO_SCORE | chess.engine.INFO_BASIC)
    score = result.info.get("score")
    return {
        "move": result.move.uci(),
        "san": board.san(result.move),
        "depth": result.info.get("depth"),
        "nodes": result.info.get("nodes"),
        "score": None if score is None else score.white().score(mate_score=100_000),
        "seconds": round(time.perf_counter() - start, 3),
    }


# ============================================================
# Elo predictor
# ============================================================

def _explain(moves, time_control, result, termination, eco, start_eval, first_side):
    average, per_player = model.explain(moves, time_control, result, termination,
                                        eco, start_eval, first_side)
    reasons = []
    for contributions in per_player:
        top = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))[:TOP_FEATURES]
        reasons.append([
            {"feature": name, "label": predictor.FEATURE_LABELS.get(name, name),
             "points": round(points)}
            for name, points in top
        ])
    return round(average), reasons


def _clean(row):
    """Feature row -> JSON-safe dict (NaN -> None)."""
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}


def _rate(moves, time_control, result, termination, eco="?", start_eval=20,
          first_side=0, explain=True):
    white, black, white_row, black_row = model.predict(
        moves, time_control, result, termination, eco, start_eval, first_side
    )
    answer = {
        "white": white,
        "black": black,
        "plies": len(moves),
        "reliable": len(moves) >= RELIABLE_PLIES,
        "speed": predictor.speed_of(time_control),
        "white_stats": _clean(white_row),
        "black_stats": _clean(black_row),
    }
    if explain:
        average, reasons = _explain(moves, time_control, result, termination,
                                    eco, start_eval, first_side)
        answer["average"] = average
        answer["white_reasons"], answer["black_reasons"] = reasons
    return answer


class PredictRequest(BaseModel):
    time_control: str                # "180+2"
    sans: list[str]
    evals: list[int | None]          # centipawns after each move, White's view
    clocks: list[float | None]       # seconds left after each move
    result: str | None = None        # "1-0", "0-1", "1/2-1/2" or None (running)
    termination: str | None = None   # "Normal" or "Time forfeit"


@app.post("/api/elo/predict")
def elo_predict(request: PredictRequest):
    clocks = [None if c is None else int(c) for c in request.clocks]
    moves = features.annotated_moves(request.sans, request.evals, clocks)
    if len(moves) < 2:
        raise HTTPException(400, "Both players need at least one analysed move")
    done = len(moves) == len(request.sans)
    return _rate(moves, request.time_control,
                 request.result if done else None,
                 request.termination if done else None)


# ---- pasted games ----

_stockfish = None
_stockfish_lock = threading.Lock()


def _evaluate(board):
    """Stockfish eval in centipawns, White's view, capped like the training data."""
    global _stockfish
    with _stockfish_lock:
        if _stockfish is None:
            if not STOCKFISH_PATH.exists():
                raise HTTPException(500, f"Stockfish not found at {STOCKFISH_PATH}")
            _stockfish = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
        info = _stockfish.analyse(board, chess.engine.Limit(depth=ANALYSIS_DEPTH))
    cp = info["score"].white().score(mate_score=100_000)
    return max(-features.EVAL_CAP, min(features.EVAL_CAP, cp))


def _pgn_evals(text):
    """[%eval] values already in a PGN (lichess exports have them), else None."""
    try:
        game = chess.pgn.read_game(io.StringIO(text))
    except Exception:
        return None
    if game is None:
        return None
    evals = []
    for node in game.mainline():
        score = node.eval()
        if score is None:
            return None
        cp = score.white().score(mate_score=100_000)
        evals.append(max(-features.EVAL_CAP, min(features.EVAL_CAP, cp)))
    return evals or None


class PgnRequest(BaseModel):
    text: str


@app.post("/api/elo/pgn")
def elo_pgn(request: PgnRequest):
    try:
        info = game_text.parse_game_text(request.text)
    except ValueError as error:
        raise HTTPException(400, str(error))

    start = info["start"]
    evals = _pgn_evals(request.text)
    if evals is not None and len(evals) == len(info["sans"]) \
            and start.fen() == chess.STARTING_FEN:
        start_eval = 20
        info["notes"].append("Used the evaluations already in the PGN.")
    else:
        start_eval = 20 if start.fen() == chess.STARTING_FEN else _evaluate(start)
        board = start.copy()
        evals = []
        for san in info["sans"]:
            board.push_san(san)
            evals.append(_evaluate(board))

    moves = features.annotated_moves(info["sans"], evals, info["clocks"],
                                     start_eval, info["first_side"])
    history = []
    for n in range(2, len(moves) + 1):
        final = n == len(moves)
        white, black, *_ = model.predict(
            moves[:n], info["time_control"],
            info["result"] if final else None,
            info["termination"] if final else None,
            info["eco"], start_eval, info["first_side"],
        )
        history.append([n, white, black])

    answer = _rate(moves, info["time_control"], info["result"], info["termination"],
                   info["eco"], start_eval, info["first_side"])
    headers = info["headers"]
    answer.update({
        "start_fen": start.fen(),
        "sans": info["sans"],
        "glyph_sans": [m[0] for m in moves],
        "evals": evals,
        "clocks": info["clocks"],
        "time_control": info["time_control"],
        "result": info["result"],
        "termination": info["termination"],
        "history": history,
        "notes": info["notes"],
        "white_name": headers.get("White"),
        "black_name": headers.get("Black"),
        "white_rating": headers.get("WhiteElo"),
        "black_rating": headers.get("BlackElo"),
    })
    return answer


# ============================================================
# Saved games
# ============================================================

class SaveRequest(BaseModel):
    mode: str                         # "turk" or "local"
    white: str
    black: str
    time_control: str
    result: str
    termination: str                  # "Normal" or "Time forfeit"
    reason: str                       # "checkmate", "resignation", ...
    sans: list[str]
    ucis: list[str]
    evals: list[int | None]
    clocks: list[float | None]
    history: list[list[int]] = []     # [ply, white_elo, black_elo]
    estimate: dict | None = None      # final /api/elo/predict answer
    turk_level: int | None = None


def _pgn(record, date):
    game = chess.pgn.Game()
    game.headers["Event"] = ("Turk website game" if record["mode"] == "turk"
                             else "Local game")
    game.headers["Site"] = "Local"
    game.headers["Date"] = date.strftime("%Y.%m.%d")
    game.headers["White"] = record["white"]
    game.headers["Black"] = record["black"]
    game.headers["Result"] = record["result"]
    game.headers["TimeControl"] = record["time_control"]
    game.headers["Termination"] = record["termination"]
    estimate = record.get("estimate") or {}
    if estimate.get("white") is not None:
        game.headers["WhitePredictedElo"] = str(estimate["white"])
        game.headers["BlackPredictedElo"] = str(estimate["black"])

    node = game
    for uci, cp, clock in zip(record["ucis"], record["evals"], record["clocks"]):
        node = node.add_variation(chess.Move.from_uci(uci))
        if clock is not None:
            node.set_clock(clock)
        if cp is not None:
            node.set_eval(chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE))
    return str(game)


@app.post("/api/games")
def save_game(request: SaveRequest):
    GAMES_DIR.mkdir(exist_ok=True)
    now = dt.datetime.now()
    record = request.model_dump()
    record["id"] = now.strftime("%Y%m%d-%H%M%S-%f")
    record["played_at"] = now.isoformat(timespec="seconds")
    record["pgn"] = _pgn(record, now)
    path = GAMES_DIR / f"{record['id']}.json"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {"id": record["id"], "pgn": record["pgn"]}


SUMMARY_KEYS = ["id", "played_at", "mode", "white", "black", "time_control",
                "result", "reason", "turk_level"]


@app.get("/api/games")
def list_games():
    games = []
    if GAMES_DIR.exists():
        for path in sorted(GAMES_DIR.glob("*.json"), reverse=True):
            record = json.loads(path.read_text(encoding="utf-8"))
            summary = {key: record.get(key) for key in SUMMARY_KEYS}
            summary["plies"] = len(record["sans"])
            estimate = record.get("estimate") or {}
            summary["white_elo"] = estimate.get("white")
            summary["black_elo"] = estimate.get("black")
            games.append(summary)
    return games


GAME_ID = re.compile(r"^[0-9-]+$")


class ReviewCache(BaseModel):
    depth: int
    evals: list[dict]     # one per position: cp, mate, best, pv (see web/src/lib/review.ts)


@app.post("/api/games/{game_id}/review")
def save_review(game_id: str, request: ReviewCache):
    """Keeps a game review's Stockfish analysis, so reopening it is instant."""
    path = GAMES_DIR / f"{game_id}.json"
    if not GAME_ID.match(game_id) or not path.exists():
        raise HTTPException(404, "No such game")
    record = json.loads(path.read_text(encoding="utf-8"))
    record["review"] = request.model_dump()
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {"ok": True}


@app.get("/api/games/{game_id}")
def get_game(game_id: str):
    path = GAMES_DIR / f"{game_id}.json"
    if not GAME_ID.match(game_id) or not path.exists():
        raise HTTPException(404, "No such game")
    return json.loads(path.read_text(encoding="utf-8"))


# ============================================================
# Explainer pages: the project's measured results, read live from
# results/ so the pages always show the latest run.
# ============================================================

RESULTS_DIR = PROJECT_DIR / "results"


def _csv(path):
    """A CSV file as a list of dicts, numbers as numbers ([] if missing)."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return rows


@app.get("/api/results/elo")
def elo_results():
    return {
        "model_scores": _csv(RESULTS_DIR / "model_scores.csv"),
        "feature_importance": _csv(RESULTS_DIR / "feature_importance.csv"),
        "error_by_band": _csv(RESULTS_DIR / "error_by_rating_band.csv"),
        "learning_curve": _csv(RESULTS_DIR / "learning_curve.csv"),
        "ridge_coefficients": _csv(RESULTS_DIR / "ridge_coefficients.csv"),
        "history_scores": _csv(RESULTS_DIR / "history" / "model_scores_by_run.csv"),
        "subset_buckets": _csv(PROJECT_DIR / "data" / "subset_bucket_counts.csv"),
    }


@app.get("/api/results/engine")
def engine_results():
    path = RESULTS_DIR / "engine_benchmark.json"
    if not path.exists():
        raise HTTPException(404, "Run engine/benchmark.py first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/results/accuracy")
def accuracy_results():
    """experiments/turk_vs_stockfish.py's output (Turk vs Stockfish on real positions)."""
    path = RESULTS_DIR / "turk_vs_stockfish.json"
    if not path.exists():
        raise HTTPException(404, "Run experiments/turk_vs_stockfish.py first")
    return json.loads(path.read_text(encoding="utf-8"))


# ---- Turk vs Stockfish ladders (experiments/ladder.py, in its own process) ----

ARENA_DIR = RESULTS_DIR / "arena"
_ladders = {}   # job id -> subprocess.Popen


class LadderRequest(BaseModel):
    levels: list[int] = [1]
    elos: list[int] = [1320, 1600]
    games: int = 4
    sf_time: float = 0.1


@app.post("/api/arena/ladder")
def start_ladder(request: LadderRequest):
    import subprocess
    if any(p.poll() is None for p in _ladders.values()):
        raise HTTPException(409, "A ladder is already running; stop it first")
    levels = sorted({max(1, min(4, l)) for l in request.levels})
    elos = sorted({max(1320, min(3190, e)) for e in request.elos})
    games = max(1, min(50, request.games))
    job = f"ladder-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    ARENA_DIR.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(PROJECT_DIR / "experiments" / "ladder.py"),
               "--levels", *map(str, levels), "--elos", *map(str, elos),
               "--games", str(games), "--sf-time", str(max(0.01, min(2.0, request.sf_time))),
               "--out", str(ARENA_DIR / f"{job}.json")]
    _ladders[job] = subprocess.Popen(command, cwd=PROJECT_DIR,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"id": job}


def _ladder_state(path):
    state = json.loads(path.read_text(encoding="utf-8"))
    process = _ladders.get(path.stem)
    # A ladder that says "running" but whose process is gone was
    # interrupted (e.g. the website was closed). Ladders started from
    # the command line aren't ours to check: treat them as stopped only
    # if their file hasn't changed for 30 minutes.
    if state.get("status") == "running":
        gone = process.poll() is not None if process else time.time() - path.stat().st_mtime > 1800
        if gone:
            state["status"] = "stopped"
    state["id"] = path.stem
    return state


@app.get("/api/arena/ladders")
def list_ladders():
    if not ARENA_DIR.exists():
        return []
    ladders = []
    for path in sorted(ARENA_DIR.glob("*.json"), reverse=True):
        try:
            state = _ladder_state(path)
        except (json.JSONDecodeError, OSError):
            continue
        state.pop("games", None)
        ladders.append(state)
    return ladders


LADDER_ID = re.compile(r"^[A-Za-z0-9_-]+$")


@app.get("/api/arena/ladder/{job}")
def get_ladder(job: str):
    path = ARENA_DIR / f"{job}.json"
    if not LADDER_ID.match(job) or not path.exists():
        raise HTTPException(404, "No such ladder")
    return _ladder_state(path)


@app.post("/api/arena/ladder/{job}/stop")
def stop_ladder(job: str):
    if not LADDER_ID.match(job):
        raise HTTPException(404, "No such ladder")
    # The script checks for this file between moves and stops cleanly.
    (ARENA_DIR / f"{job}.stop").write_text("stop", encoding="utf-8")
    return {"ok": True}


class ThinkRequest(BaseModel):
    fen: str
    seconds: float = 1.5


@app.post("/api/turk/think")
def turk_think(request: ThinkRequest):
    """Iterative deepening on any position, depth by depth (for the demo)."""
    try:
        board = chess.Board(request.fen)
    except ValueError:
        raise HTTPException(400, "Not a valid FEN")
    if board.is_game_over():
        raise HTTPException(400, "The game is already over in this position")
    seconds = max(0.05, min(request.seconds, 5.0))
    move, score, nodes, depth, stats, _ = turk_search.iterative_deepening_tt_root(
        board, seconds, stop_mid_depth=True
    )
    return {
        "move": board.san(move), "uci": move.uci(), "score": score,
        "depth": depth, "nodes": nodes,
        "per_depth": [{"depth": d, "score": s, "nodes": n, "seconds": round(t, 3)}
                      for d, s, n, t in stats],
    }


@app.get("/api/turk/tables")
def turk_tables():
    """Turk's piece values and piece-square tables (index = square, a1 = 0)."""
    names = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
             chess.ROOK: "rook", chess.QUEEN: "queen"}
    tables = {names[p]: t for p, t in turk_eval.PIECE_SQUARE_TABLES.items()}
    tables["king (middlegame)"] = turk_eval.KING_MIDDLEGAME_TABLE
    tables["king (endgame)"] = turk_eval.KING_ENDGAME_TABLE
    return {
        "values": {names[p]: v for p, v in turk_eval.PIECE_VALUES.items() if p in names},
        "tables": tables,
    }


class FenRequest(BaseModel):
    fen: str


@app.post("/api/turk/evaluate")
def turk_evaluate(request: FenRequest):
    """
    Turk's evaluation of a position, split into its five parts for each
    side (the same pieces evaluation._side_score adds up).
    """
    try:
        board = chess.Board(request.fen)
    except ValueError:
        raise HTTPException(400, "Not a valid FEN")
    is_endgame = all(turk_eval._non_pawn_material(board, c) <= turk_eval.ENDGAME_MATERIAL_THRESHOLD
                     for c in (chess.WHITE, chess.BLACK))
    sides = {}
    for color, name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        material = placement = 0
        for piece_type, table in turk_eval.PIECE_SQUARE_TABLES.items():
            for square in board.pieces(piece_type, color):
                material += turk_eval.PIECE_VALUES[piece_type]
                placement += turk_eval._table_value(table, square, color)
        king = board.king(color)
        if king is not None:
            king_table = (turk_eval.KING_ENDGAME_TABLE if is_endgame
                          else turk_eval.KING_MIDDLEGAME_TABLE)
            placement += turk_eval._table_value(king_table, king, color)
        sides[name] = {
            "material": material,
            "placement": placement,
            "pawn_structure": turk_eval._pawn_structure_score(board, color),
            "king_safety": turk_eval._king_safety_score(board, color),
            "mobility": turk_eval._mobility_score(board, color) * turk_eval.MOBILITY_WEIGHT,
        }
    return {"total": turk_eval.evaluate(board), "endgame": is_endgame, "sides": sides}


class CompareRequest(BaseModel):
    fen: str
    depth: int = 3


@app.post("/api/turk/compare")
def turk_compare(request: CompareRequest):
    """
    The same position searched by each step of Turk's search, at one
    depth: same answer (minimax vs alpha-beta), far fewer positions.
    """
    try:
        board = chess.Board(request.fen)
    except ValueError:
        raise HTTPException(400, "Not a valid FEN")
    if board.is_game_over():
        raise HTTPException(400, "The game is already over in this position")
    depth = max(1, min(request.depth, 3))   # plain minimax gets slow past 3
    searches = [
        ("Minimax", turk_search.minimax_root),
        ("Alpha-beta", turk_search.alpha_beta_root),
        ("+ Move ordering", turk_search.alpha_beta_ordered_root),
        ("+ Quiescence", turk_search.alpha_beta_quiescent_root),
        ("+ Transposition table",
         lambda b, d: turk_search.alpha_beta_tt_root(b, d, TranspositionTable())),
    ]
    rows = []
    for name, function in searches:
        start = time.perf_counter()
        move, score, nodes = function(board.copy(), depth)
        rows.append({"search": name, "move": board.san(move), "score": score,
                     "nodes": nodes, "seconds": round(time.perf_counter() - start, 3)})
    return {"depth": depth, "rows": rows}


# ============================================================
# The website itself (after `npm run build` in web/)
# ============================================================

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def website(path: str):
        # Real files (sounds, pieces, Stockfish) are served as they are;
        # every other address is a page of the single-page app.
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and WEB_DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(WEB_DIST / "index.html")
