# Turk Engine: Plan

This is the plan for the FAI part of the project (Turk), based on `Project Proposal.docx` and the existing Elo work in `elo/`.

**Status (2026-10-16): steps 1–10 are all built and tested.** Only the stretch goal (MCTS) and the fuller strength-dial calibration described at the end of this document remain. See `engine/METHODOLOGY.md` for what was measured at every step.

**Ground rules (from the proposal and earlier decisions):**
- `python-chess` is used **only for the rules**: legal moves, making/undoing moves, checkmate/stalemate/draw detection, FEN/PGN. Everything that *thinks* (search, evaluation, move ordering, hashing) is our own code.
- Stockfish is used **only as a yardstick** (to measure our engine), never inside it.
- pygame for everything visual, reusing the existing board and the piece images in `assets/pieces/`.
- Simple, readable code over small strength gains. Every step gets explained in a write-up for the teachers, like `elo/METHODOLOGY.md`.

---

## Folder layout

```
engine/
  evaluation.py   – the evaluation function U(s), in centipawns
  ordering.py     – move ordering: MVV-LVA, killer moves
  hashing.py      – Zobrist hashing + transposition table
  search.py       – random, greedy, minimax, alpha-beta, ordering, quiescence,
                    iterative deepening, transposition-table search
  matches.py      – engine vs baselines / vs Stockfish: win-draw-loss, ACPL,
                    search efficiency
  test_search.py  – correctness + node-count checks for every search step
  test_matches.py – cheap, Stockfish-free checks for the match harness
  METHODOLOGY.md  – the teacher-facing write-up for FAI

elo/
  vs_turk.py      – "Play vs Turk" mode on the live board (new)
  live_board.py   – unchanged except for the one new start-screen button
```

`elo/` otherwise stays as it was. `elo/vs_turk.py` is the one place the two halves of the project actually meet: it imports from `engine/` and reuses `elo/live_board.py`'s `Game`/`Analyzer`/`EloModel` unchanged.

---

## Step-by-step build order

Each step ends with something we can run and measure, so the report gets a number at every stage (like `results/history/` for the Elo model).

### Step 1: Baselines (the performance floor)
- **Random mover:** picks any legal move.
- **Greedy 1-ply:** tries every move, keeps the one with the best material count after it.
- A tiny match script plays them against each other. Greedy should crush random. This also tests the match/benchmark harness before the real engine exists.

### Step 2: Evaluation function `U(s)`
Scored in centipawns (100 = one pawn) from White's point of view, so it lines up with the Stockfish evals the Elo model already uses. Built in layers, each one testable alone:
1. **Material:** P=100, N=320, B=330, R=500, Q=900.
2. **Piece-square tables:** a bonus/penalty for each piece on each square (knights in the centre good, on the rim bad, etc.). Separate king tables for middlegame and endgame, switched by how much material is left.
3. **Pawn structure:** penalties for doubled and isolated pawns, bonus for passed pawns (bigger the further they've advanced).
4. **King safety:** bonus for pawns shielding the castled king, penalty for open files next to it.
5. **Mobility:** small bonus per legal move available.
- Terminal states: checkmate = ±100000 (adjusted by depth so the engine prefers the *fastest* mate), stalemate and other draws = 0.
- "Tuned empirically" (proposal): we compare our eval to Stockfish's on positions from our lichess subset and adjust the weights by hand. Kept simple: a few weight changes, each one measured.

### Step 3: Plain minimax
- Written in the textbook max/min form (two branches, one for White, one for Black) so it matches the lecture slides.
- Run at depth 1–3 and count **nodes visited**. This is the "exponential blow-up" chart: roughly 30× more nodes per extra ply.

### Step 4: Alpha-beta pruning
- Same structure as minimax, plus α and β.
- **Correctness check:** on a set of test positions, alpha-beta must return the **same move and score** as minimax at the same depth (proposal requirement). An automated test does this.
- Chart: nodes of minimax vs alpha-beta per depth.

### Step 5: Move ordering
- **MVV-LVA:** search captures first, "most valuable victim, least valuable attacker" (pawn takes queen before queen takes pawn).
- **Killer moves:** quiet moves that caused a cutoff at the same depth elsewhere are tried early.
- Chart: alpha-beta nodes with vs without ordering. Good ordering is what makes alpha-beta actually fast.

### Step 6: Quiescence search
- At the depth limit, keep searching **captures only** until the position is quiet. Stops the engine from thinking "I'm a queen up" in the middle of an exchange (the horizon effect).
- Demo position for the report: one where depth-limited search blunders and quiescence fixes it.

### Step 7: Iterative deepening + time limit
- Search depth 1, then 2, then 3… until time runs out, always keeping the best move from the last finished depth. The engine becomes "anytime": it can play under a clock.
- The previous depth's best move is searched first at the next depth (free move ordering).
- Time management: spend about `time_left / 30 + increment` per move.

### Step 8: Zobrist hashing + transposition table
- Our own Zobrist hash: a random 64-bit number per (piece, square), side to move, castling rights and en-passant file, XORed together.
- The table stores (depth, score, best move, exact/lower/upper bound) per position, so positions reached by different move orders are not searched twice.
- Chart: nodes with vs without the table.

### Step 9: Measuring strength
- **vs baselines:** win/draw/loss against random, greedy, and our own lower depths.
- **vs Stockfish at limited strength:** Stockfish's `UCI_LimitStrength` / `UCI_Elo` setting (1320 and up) gives opponents of known strength, so we can estimate Turk's rating.
- **Move quality:** ACPL of Turk's moves measured by Stockfish, the same number the Elo model uses.
- **Search efficiency:** nodes per second, time per move, effective branching factor.
- **Zero illegal moves:** guaranteed by python-chess, and asserted in every match.

### Step 10: Play against it in pygame
See the next section.

### Stretch: MCTS
Only if time is left: a Monte Carlo Tree Search player, benchmarked head-to-head against alpha-beta on the same positions.

**Speed expectation:** python-chess is pure Python, so expect a few thousand to a few tens of thousands of nodes per second. With alpha-beta, ordering and quiescence that should reach depth 4–5 in a few seconds, which is plenty for a fun opponent and for the course. We don't chase raw speed.

---

## How it plugs into the Elo predictor

### 1. Play vs Turk on the existing board — **built** (`elo/vs_turk.py`)
- `elo/live_board.py` has a third start-screen option, **"Play vs Turk"**, next to 2-player and pasted-game review. Same board drawing, same piece images, same clocks and time controls — `live_board.py` itself only gained one new start-screen button.
- The engine thinks in a **background thread** (`TurkWorker`), exactly like the Stockfish `Analyzer`, so the window never freezes. A "Turk is thinking…" line shows while it searches.
- The human picks a colour and one of 4 levels (currently labelled by thinking time, not yet by a calibrated Elo rating — see §3 below).

### 2. Rating the human (no change to the Elo model) — **built**
- The human's moves are rated exactly like today: Stockfish evals → `features.player_rows()` → the per-speed gradient-boosting model. The Elo model was trained on Stockfish evals, so **Stockfish keeps that job**. Using Turk's eval there would change the meaning of ACPL and make the estimates wrong. `vs_turk.py` pushes Turk's moves through the identical `Game.play()` a human move uses, so this is automatic rather than something extra to maintain.
- Multi-game averaging (METHODOLOGY §7: one game is noisy, several are much better) is not built — each game's estimate still stands alone.

### 3. Strength dial — **partially built, calibration still open**
Levels exist (`elo/vs_turk.py`'s `LEVELS`, four thinking-time budgets) and Turk has been played against Stockfish at its floor rating (1320 Elo) and beaten convincingly at both tested budgets, with ACPL dropping from 54.8 to 14.2 as thinking time triples (see `engine/METHODOLOGY.md` §9) — real evidence that more search time means measurably better play. What is **not** done yet:
- Calibrating each level against a *range* of Stockfish ratings (only the floor has been tested), to actually name an Elo per level instead of a thinking time.
- Cross-checking that calibration by running **our own Elo predictor on Turk's own moves** (`engine/matches.py` + `elo/`'s model) — proposed, not yet run.
- No random noise has been added at low levels; a low level currently just means "little search time", not "intentionally human-like mistakes". Simpler, and matches the project's keep-it-simple preference; worth reconsidering only if a low level turns out to blunder in an unconvincing, obviously-mechanical way rather than a believably weak one.
- **Adaptive opponent** (the predictor's estimate of the human picks the next game's level) is not built.

### 4. Eval bars and game review (from the existing planned changes)
- The planned eval bars get the **Turk bar** already mentioned in §8: our eval next to Stockfish's, to show how a hand-written eval compares.
- The planned game-review screen can show "Turk would have played…" next to Stockfish's best move.

---

## What the reports get out of this

| Course | Material |
|---|---|
| FAI | nodes vs depth (minimax vs alpha-beta vs ordering vs TT), same-move proof, quiescence demo, win rates, Stockfish-calibrated rating, ACPL |
| ML | the predictor rating a non-human player, adaptive difficulty, multi-game averaging |
