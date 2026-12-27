# Phase 3: the website

The pygame app became a website. The AI stays in Python and stays the
focus; the website is a nicer window onto it. Everything runs locally
on the laptop (no hosting, no git for now).

## Running it

```
.venv\Scripts\python.exe website.py
```

Opens http://localhost:8000. If anything in `web/` changed since the
last build, it rebuilds first (`npm run build`, needs Node.js).
For working on the pages: also run `npm run dev` in `web/` and use
http://localhost:5173 (reloads on every edit; `/api` is passed to the
Python server on port 8000).

The pygame app (`main.py`) still works as before.

## How it fits together

```
 Browser (web/, React)                          Python server (server/app.py)
 -----------------------------------            ---------------------------------------
 board (chessground), clocks, sounds   --JSON-> Turk:        engine/search.py
 Stockfish 19 WASM (eval bar + evals)  <------- Elo model:   elo/predictor.py, features.py, models/
 charts (Recharts), explainer pages             Pasted PGNs: elo/game_text.py + native Stockfish
                                                Games:       saved_games/*.json
                                                Results:     results/*.csv, engine_benchmark.json
```

- **Stockfish runs in the browser** (Stockfish 19, WebAssembly, single
  thread, in a Web Worker) for every move's evaluation at depth 16, the
  same depth as the pygame board. The native Stockfish binary is only
  used by the server for pasted games that have no `[%eval]` tags.
- **Turk and the Elo model run in Python**, unchanged apart from the
  time fix below. `elo/predictor.py` (model loading, prediction, SHAP
  explanations) and `elo/game_text.py` (reading pasted games) were split
  out of `live_board.py` / `review.py` so the server can use them
  without pygame; the pygame files import them.

### API (server/app.py)

| Endpoint | Does |
|---|---|
| `POST /api/turk/move` | Turk's move for a game (UCI move list, level, Turk's clock + increment) -> move, score, depth, positions searched, time |
| `POST /api/elo/predict` | moves (SAN), evals, clocks, time control, result -> both ratings, per-player stats, top reasons (SHAP) |
| `POST /api/elo/pgn` | rate a pasted game (PGN / move list / UCI / FEN + moves) -> ratings, evals, history per move |
| `GET/POST /api/games`, `GET /api/games/{id}` | list / save / load finished games (`saved_games/`) |
| `POST /api/stockfish/move` | Stockfish's move for an arena game (one process per game; rating, skill level or full strength) |
| `POST /api/arena/ladder`, `GET /api/arena/ladders`, `GET /api/arena/ladder/{id}`, `POST .../stop` | start / list / watch / stop ladders (`results/arena/*.json`) |
| `GET /api/results/accuracy` | `experiments/turk_vs_stockfish.py`'s results |
| `POST /api/games/{id}/review` | cache a game review's Stockfish analysis inside the saved game |
| `GET /api/results/elo`, `GET /api/results/engine` | the measured results for the explainer charts |
| `GET /api/turk/tables`, `POST /api/turk/evaluate`, `/think`, `/compare` | Turk's lab on the "How Turk works" page |

## Pages

| Page | What's there |
|---|---|
| Home | what the project is, links |
| Play Turk / Play a friend | setup (time control, side, level), board, clocks, eval bar, live Elo with "why these numbers", Turk's search stats, move list, result card |
| Elo predictor | paste a game -> both ratings, replay with eval and Elo graphs |
| My games | every finished game, newest first; replay, copy PGN / moves / FEN, download PGN, send to the predictor |
| How Turk works | evaluation (piece-square heatmaps), minimax / alpha-beta tree, nodes-per-depth chart, move ordering, quiescence, iterative deepening and time, transposition table, Turk's lab, strength vs Stockfish |
| How the Elo predictor works | data and balancing, features, five models compared, error by rating, learning curve, importance, ridge coefficients, live pipeline, limitations |
| Turk vs Stockfish (`/arena`) | **Watch a game:** Turk (level 1-4) vs Stockfish at a set rating (UCI_Elo 1320-3190), a Skill Level (0-20, uncalibrated, below 1320) or full strength; real clocks with the same time rule for both (clock / 30 + increment; Turk capped by its level, Stockfish at 3 s); eval bar, both engines' search stats, both live Elo estimates; saved to My games, so Game review works. **Match & ladder:** N games per (Turk level, Stockfish rating), colours alternating, run by `experiments/ladder.py` in its own process (the site stays responsive; stop any time): W/D/L, score %, implied rating gap, maximum-likelihood rating with 95% range, Turk's ACPL, and what the Elo predictor says about Turk's moves |
| Game review | every move labelled (Best / Excellent / Good / Forced / Inaccuracy / Mistake / Blunder), accuracy, ACPL, label counts and Elo per player, clickable eval graph, key moments, Stockfish's best move (green arrow) and Turk's choice (blue arrow) per move, a one-line explanation from the engine line, "Retry this move". From the result card, My games, a saved game, or the Elo predictor |

## QoL features

| Feature | How |
|---|---|
| Drag and drop | chessground (click-to-move still works) |
| Premove one move ahead | chessground premove, vs Turk; plays the instant Turk moves; premove promotions are queens |
| Sounds | lichess "standard" set (AGPLv3+) in `web/public/sounds/`: move, capture, low time, start/end, illegal, premove. Add `Check.mp3`, `Castle.mp3`, `Promote.mp3`, `Premove.mp3`, `GameEnd.mp3` there to override; missing ones fall back to the closest sound |
| Elo hide toggle, eval bar toggle, sound toggle | switches on the game panel, remembered in the browser |
| Time controls | shown as minutes \| increment seconds (`3 \| 2`); presets 1\|0, 3\|0, 3\|2, 5\|0, 10\|0 and Custom |
| Clocks | m:ss, tenths under 20 s; start after both first moves and the first moves get no increment, like lichess |
| Game history | `saved_games/`, My games page |
| Copy / download | PGN (with `[%clk]` and `[%eval]`), move list, FEN of the shown position |
| Other | promotion picker, step through moves (arrow keys), flip board (F), resign, draw by agreement (2 players), flag with insufficient material = draw |

## Turk time fix (engine/search.py, Step 10)

The 1755 vs 1125 game showed Turk could overrun its time badly: the
budget was only checked between depths. Now:

1. `iterative_deepening_tt_root(..., stop_mid_depth=True)` abandons a
   depth that is still running when time is up and plays the last
   finished depth's move (depth 1 always finishes).
2. `time_budget(level_seconds, clock, increment)` = clock / 30 +
   increment, at most half the clock and never more than the level.

Used by the website and by the pygame Play vs Turk. Tested in
`engine/test_search.py` (`check_stop_mid_depth`).

## Why the Elo predictor misjudges Turk games (not fixed, explained)

No bug in the side handling. The model learned from human games
between similar ratings, so `opp_acpl` (11.5% importance) pulls the two
estimates towards each other, and an engine's clock use and openings
are out of distribution. Ideas for later: compare predictions with the
opponent features neutralised, or retrain a variant without `opp_acpl`.
Every game is now saved with clocks and evals, so odd estimates can be
replayed and explained.

## Game review (web/src/pages/Review.tsx, web/src/lib/review.ts)

- **Analysis:** Stockfish 19 in the browser checks every position at depth 18 (deeper than live play's 16), about half a second each, with a progress bar. For saved games the result is stored in the game's JSON (`review`), so reopening is instant.
- **Labels** come from the drop in the mover's winning chances (lichess's win% formula, the same as `elo/features.py`), so the review and the Elo model agree on what a mistake is: Forced = only legal move; Best = Stockfish's own choice; Excellent < 2%; Good < 5%; Inaccuracy >= 5%; Mistake >= 10%; Blunder >= 15% (the last three are lichess's ?! ? ?? thresholds, `features.annotation_glyph`). No "Book" (we have no opening database) and no "Brilliant".
- **Note:** because labels use winning chances, a move in an already lost position can be "Good" even if it drops material (losing more when you're 7 pawns down barely changes your chances). That's lichess's view too, and it's what the Elo model sees.
- **Per player:** accuracy (mean lichess per-move accuracy), ACPL, label counts, and an Elo estimate from the review's own evaluations.
- **Explanations** are built only from the engine's line: the opponent's best reply (and what it captures), a mate allowed or missed, and Stockfish's preferred move with its eval.
- **What would Turk play?** asks the real engine (1 s) for the position before the move.
- **Retry this move** (inaccuracies, mistakes, blunders): play another move on the board; Stockfish (depth 14) says whether it keeps your winning chances within 5%.

## Stockfish

The Stockfish 18 binary now lives in the project's `stockfish/` folder. `elo/live_board.py`, `engine/matches.py` and `server/app.py` look there first and fall back to `Documents\stockfish\`.

## Experiments (`experiments/`)

Scripts that tie the engine and the Elo model together, re-runnable for the report:

- `ladder.py`: Turk vs Stockfish at fixed ratings; estimates Turk's rating per level. Default (levels 1-2, 4 ratings, 6 games each) takes ~15 min; levels 1-3 ~70 min. Writes `results/arena/*.json`.
- `turk_vs_stockfish.py`: Turk's evaluation and move choice vs Stockfish on real positions. 200 positions take ~2 min. Writes `results/turk_vs_stockfish.json`.

## Still to do

- Design polish pass and phone layout check.
- Calibrate Turk's levels against more Stockfish ratings (ENGINE_PLAN.md).
