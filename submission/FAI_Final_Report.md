---
title: "Turk: An Adversarial Search-Based Playable Chess Engine"
subtitle: "ECSCT24301 – Foundation of AI · Final Project Report (Applied AI Project Track)"
---

**Adani University**
Faculty of Engineering Sciences and Technology (FEST)
Department of Computer Science and Engineering (AI-ML)

| | |
|---|---|
| **Course** | ECSCT24301 – Foundation of AI |
| **Academic year** | 2026–27 (Odd Semester) |
| **Track** | Applied AI Project Track (Game Playing & Adversarial Search, Unit 2) |
| **Supervisor** | [Supervisor name] |
| **Team (CSE AI-ML, A-A2)** | Namra Shah (2410111156) · Kalp Joshi (2410111906) · Saumya Bhatt (2410111902) |
| **Repository** | [GitHub repository URL] |
| **Submission date** | [DD Month 2026] |

---

## Abstract

Chess is a two-player, zero-sum, deterministic, fully observable game whose state space (about 10^43–10^47 legal positions) rules out exhaustive search. We built **Turk**, a playable chess engine written from scratch in Python, in which every component that "thinks" (search, evaluation, move ordering, hashing) is our own code; the `python-chess` library supplies only the rules of the game. Starting from two baselines (a random mover and a greedy one-ply searcher), we added, one measured step at a time: plain minimax, alpha-beta pruning, move ordering (MVV-LVA and killer moves), quiescence search, iterative deepening under a time budget, and a Zobrist-hashed transposition table. The evaluation function combines material, piece-square tables (with separate middlegame and endgame king tables), pawn structure, king safety and pseudo-legal mobility.

At depth 4, alpha-beta with move ordering searches only 0.7–1.3% of the nodes plain minimax needs, while returning the identical score, which our automated tests assert on every test position. Sharing one transposition table across iterative-deepening depths cuts the nodes needed to reach depth 6 by 57% with an identical best move. In 72 games against Stockfish 18 limited to fixed ratings (1320–2200), Turk's three thinking-time levels rate about **1540, 1830 and 2050 Elo** (95% ranges ±190). On 200 positions from real games, Turk picks Stockfish's best move 51% of the time and, after half a second of search, its evaluation correlates 0.95 with Stockfish's. The engine is demonstrated through a local website where a user can play Turk, watch it play Stockfish, inspect its search depth by depth, and review games. The main limitations are Python's speed (10,000–14,000 nodes per second), a hand-tuned evaluation, and a shallow horizon of 4–6 plies.

---

## 1. Introduction & Background

Game playing is the classical test bed for adversarial search: the rules are exact, outcomes are unambiguous, and the branching factor (about 30–35 legal moves per position in chess) makes brute force impossible beyond a few plies. Shannon (1950) proposed the "Type A" strategy that every modern alpha-beta engine still follows: search a fixed-depth game tree and score its leaves with a heuristic evaluation function. Knuth and Moore (1975) proved that alpha-beta pruning returns the same value as minimax while examining, in the best case, only about b^(d/2) leaves instead of b^d. Deep Blue (Campbell et al., 2002) showed how far this paradigm scales with hardware and engineering, while AlphaZero (Silver et al., 2018) showed an alternative based on learned evaluation and Monte Carlo Tree Search.

**Scope.** Our goal was a complete agent that (a) never plays an illegal move, (b) handles check, checkmate, stalemate and draw rules, (c) plays under a real chess clock, and (d) whose strength and search efficiency are measured against a calibrated reference (Stockfish), not asserted. The principles used are those of Unit 2: game-tree search, minimax, alpha-beta pruning, depth-limited search with a heuristic evaluation function, and iterative deepening.

**Link to the companion ML project.** The same application includes an Elo predictor built for the Machine Learning Essentials course. It is described there; this report uses it only once, as a cross-check of Turk's strength (Section 7.3).

---

## 2. Problem Formulation & Environment Modeling

### 2.1 PEAS

| Component | Specification |
|---|---|
| **Performance measure** | Game result (win 1, draw ½, loss 0) against baselines and Stockfish at fixed ratings; rating estimated from those results; move quality as centipawn loss against Stockfish; nodes searched and time per move; zero illegal moves; correct handling of check, mate, stalemate and draws |
| **Environment** | Standard 8×8 board and FIDE rules, one opponent (human or engine), a chess clock |
| **Actuators** | Applying the chosen legal move (including castling, en passant and promotion) and sending it to the board / web interface |
| **Sensors** | The current position (FEN: placement, side to move, castling rights, en-passant square, move clocks), the move history, and the remaining clock time and increment |

**Environment properties:** fully observable, deterministic, sequential, discrete, static while the agent deliberates (semi-dynamic once the clock is considered), two-agent, competitive and zero-sum, known rules.

### 2.2 Formal definition

- **State** *s*: board placement of up to 32 pieces on 64 squares, side to move ∈ {White, Black}, castling rights ⊆ {K, Q, k, q}, en-passant file (or none), half-move clock and full-move number.
- **Initial state** *s₀*: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`.
- **Player function** PLAYER(*s*): the side to move.
- **Actions** ACTIONS(*s*): all pseudo-legal moves for the side to move, filtered to those that do not leave its own king in check; includes castling, en passant and promotion. |ACTIONS(*s₀*)| = 20; a typical middlegame has 30–40.
- **Transition model** RESULT(*s*, *a*): make the move, update castling rights, en-passant square and clocks, toggle side to move.
- **Terminal test** TERMINAL(*s*): checkmate, stalemate, insufficient material, the 50-move rule, or (at the game level) threefold repetition, resignation or a flag fall.
- **Utility** UTILITY(*s*, White) = +∞ (win), 0 (draw), −∞ (loss). In the search, a mate is scored ±(100,000 − ply), so a faster mate is always preferred.
- **Cut-off evaluation** U(*s*): for non-terminal states at the search horizon, a heuristic estimate in centipawns from White's point of view (Section 4.2). Chess has no path cost; the practical "cost" is the node and time budget per move.

**Branching factor (measured).** Plain minimax visited 206,604 nodes at depth 4 from the start position and about 1.0 million in the two middlegame test positions, an effective branching factor of 21 (opening) to 32 (middlegame).

---

## 3. Related Work

As an Applied-Track project a literature review is not mandatory; the works that shaped our design are:

- **Shannon (1950)** defined depth-limited minimax with a heuristic evaluation (material plus positional terms), the structure of Turk.
- **Knuth & Moore (1975)** analysed alpha-beta and its best case of O(b^(d/2)), which our node counts test empirically.
- **Zobrist (1970)** introduced the XOR-based position hash used for our transposition table.
- **Campbell, Hoane & Hsu (2002)** describe Deep Blue's selective search and evaluation; our quiescence search and iterative deepening are the same ideas at small scale.
- **Silver et al. (2018)** replaced handcrafted evaluation with a learned network and MCTS. We list MCTS as future work and use this contrast to explain the limits of a handcrafted evaluation.
- **Russell & Norvig (2021)** provide the formal game definition (Section 2.2) and the properties of each algorithm used in Section 4.

---

## 4. Methodology & Algorithmic Architecture

### 4.1 Architecture

```
 Position (python-chess Board: rules only)
        │
        ▼
 iterative_deepening_tt_root(board, time budget)        engine/search.py
   for depth = 1, 2, 3, …  until time runs out
        │  best move of previous depth searched first
        ▼
 alpha_beta_tt(depth, α, β)  ──► transposition table   engine/hashing.py
        │   probe / store (Zobrist key, depth, score, flag, best move)
        │   order_moves: TT move ▸ captures by MVV-LVA ▸ killers ▸ rest   engine/ordering.py
        ▼
 depth = 0 → quiescence(α, β): captures only, stand-pat
        ▼
 evaluate(s) = material + PST + pawn structure + king safety + mobility   engine/evaluation.py
```

### 4.2 Evaluation function U(s)

U(s) = Σ over both colours (sign +1 for White, −1 for Black) of:

| Term | Definition |
|---|---|
| Material | P 100, N 320, B 330, R 500, Q 900 centipawns |
| Piece-square tables | a per-square bonus for each piece type; the king uses a middlegame table (shelter) or an endgame table (centralisation), switched when a side's non-pawn material falls below 1,300 cp |
| Pawn structure | −15 per doubled pawn, −20 per isolated pawn, passed-pawn bonus 0, 10, 15, 25, 40, 60, 90 by rank |
| King safety | +10 per shielding pawn in front of a castled king (pawn-only proxy) |
| Mobility | +2 per pseudo-legal move |

Mate = ±(100,000 − ply); stalemate, insufficient material and the 50-move rule = 0.

### 4.3 Search algorithms

**Baselines.** `random_move` chooses uniformly among legal moves. `greedy_move` evaluates every successor with U and keeps the best, so it looks one ply ahead and ignores the reply.

**Minimax** (textbook max/min form):

```
MINIMAX(s, d):
  if d = 0 or TERMINAL(s): return U(s)
  if PLAYER(s) = White: return max over a in ACTIONS(s) of MINIMAX(RESULT(s,a), d-1)
  else:                 return min over a in ACTIONS(s) of MINIMAX(RESULT(s,a), d-1)
```

**Alpha-beta with ordering, quiescence and transposition table** (the engine actually used):

```
ALPHA_BETA_TT(s, d, α, β):
  entry ← TT[zobrist(s)]
  if entry.depth ≥ d and its bound (EXACT / LOWER / UPPER) settles the window: return entry.score
  if TERMINAL(s): return U(s)
  if d = 0: return QUIESCENCE(s, α, β)
  for a in ORDER(ACTIONS(s), entry.move, killers[ply]):       # TT move, MVV-LVA, killers
      v ← ALPHA_BETA_TT(RESULT(s,a), d-1, α, β)
      update best (max for White / min for Black), α or β
      if α ≥ β: store a as a killer if quiet; break               # cut-off
  TT[zobrist(s)] ← (d, best, flag from original window, best move)
  return best

QUIESCENCE(s, α, β):                    # captures only, at most 8 extra plies
  stand_pat ← U(s);  if stand_pat already causes a cut-off: return stand_pat
  for capture c in MVV-LVA order: search RESULT(s,c) and update α/β as above
```

**Iterative deepening.** Search depth 1, 2, 3 … with one shared killer table and transposition table; the previous depth's best move is tried first. Every depth after the first has a deadline; if the clock passes it mid-depth, the search unwinds and plays the move from the last *completed* depth (depth 1 always completes). A proven mate stops the deepening early. Per-move budget = clock ÷ 30 + increment, capped at half the clock and at the level's maximum (0.1 s, 0.5 s, 1.5 s or 3 s).

### 4.4 Theoretical properties

| Algorithm | Complete? | Optimal? | Time | Space |
|---|---|---|---|---|
| Random / greedy | yes (always returns a legal move) | no | O(b) per move | O(b) |
| Minimax, depth d | yes (finite tree) | yes, w.r.t. U at depth d against an optimal opponent | O(b^d) | O(bd) |
| Alpha-beta | yes | **same value as minimax** | O(b^(d/2)) best case, O(b^d) worst | O(bd) |
| + move ordering | yes | same value | approaches the best case | O(bd) + killers O(d) |
| + quiescence | yes (capped at 8 plies) | same as alpha-beta on the extended, capture-resolved tree | grows with the number of captures | O(b(d+8)) |
| + iterative deepening | yes (anytime) | same as the deepest completed depth | Σ b^i ≈ b^d · b/(b−1) | O(bd) |
| + transposition table | yes | same value (entries used only at ≥ the required depth with a compatible bound) | fewer nodes on transpositions | O(table size) |

### 4.5 Heuristic properties

**Admissibility and consistency.** These properties are defined for path-cost heuristics in A* search, where h(n) must never over-estimate the remaining cost. Minimax has no path cost and U(s) is not a bound on anything; it is an estimate of the game-theoretic value. The property that matters for adversarial search, and the one we verify, is that **pruning never changes the result**:

1. *Alpha-beta = minimax.* Knuth & Moore (1975) prove that alpha-beta returns the minimax value. `test_search.py` asserts identical scores for minimax, alpha-beta and ordered alpha-beta on three test positions at depth 3, and identical scores for the transposition-table search versus quiescent alpha-beta at depth 4.
2. *Move ordering is result-neutral.* Ordering only changes the order in which moves are tried, never which moves are searched. The benchmark (Section 7) returns the same move and score at every depth with and without ordering.
3. *TT soundness.* An entry is reused only if it was searched at least as deep and its bound type is valid for the current window.
4. *Evaluation sanity.* The start position scores exactly 0; a position with White a queen up scores +973; a passed pawn's bonus rises from 0 to 60 cp as it advances.

**Counterexamples found during development** (the "trial phase" the brief asks for):

- *Horizon effect.* At depth 1, plain alpha-beta played Bxf7 (+259) in a test position because it could not see the king recapturing; quiescence correctly rejected it (+205, a quiet king move).
- *Pseudo-legal mobility* over-counts moves of pinned pieces. We accepted this because legal-move counting was the single most expensive call in the evaluation.
- *Transposition-table bug.* `tt or TranspositionTable()` silently discarded an empty table (an empty object is falsy in Python), so the cache never filled. Fixed with `is not None`.
- *Time overrun.* Checking the clock only between depths let one depth take about 10 s on a "3 s" move; fixed by checking a deadline at every node.

---

## 5. Implementation Details

| Item | Choice |
|---|---|
| Language | Python 3 |
| Rules | `python-chess` for legal-move generation, make/unmake, terminal detection and FEN/PGN only |
| Our code | `engine/evaluation.py` (357 lines), `search.py` (746), `ordering.py` (103), `hashing.py` (173), `matches.py` (257), tests (314) |
| Key data structures | Board with make/unmake (no copying); 64-entry piece-square arrays; killer table (2 moves per ply); transposition table as a Python dict keyed by a 64-bit Zobrist hash: 768 piece-square keys + side-to-move + 4 castling + 8 en-passant keys |
| State indexing | Zobrist hash = XOR of the keys that apply to the position |
| Interface | FastAPI Python server (`server/app.py`) + React web client (`web/`), plus the original pygame board |
| Reference | Stockfish 18 (UCI) as an external yardstick only, never inside Turk |

**Edge cases handled:** no legal moves (mate or stalemate) returns a terminal score instead of searching; promotion to any piece in search (queen by default in the UI); en passant and castling through python-chess; a near-zero time budget still returns a depth-1 move; a forced mate stops the deepening early; the board is restored exactly after a timed-out search (tested); every move from either player is checked against `board.legal_moves` in the match harness.

---

## 6. Experimental Design & Setup

| Experiment | Set-up | Measured |
|---|---|---|
| **E1. Search efficiency** (`engine/benchmark.py`) | 3 positions: start (b = 20), Italian middlegame (b ≈ 32), a position with a hanging queen (tactical); 5 search versions; depths 1–5 (minimax to 4) | nodes, time, chosen move and score |
| **E2. Time budget** | Iterative deepening with a shared TT, budgets 0.1–3 s | depth reached, nodes |
| **E3. Baselines** (`test_matches.py`) | greedy vs random; Turk (depth 3) vs greedy; 4 games each, colours alternating | W/D/L |
| **E4. Strength ladder** (`experiments/ladder.py`) | Turk levels 1–3 (0.1 / 0.5 / 1.5 s per move) vs Stockfish 18 with `UCI_LimitStrength` at 1320, 1600, 1900, 2200; 6 games per pairing, colours alternating; Stockfish 0.1 s/move; 200-ply cap = draw; **72 games** | score; maximum-likelihood rating with a 95% likelihood-ratio range |
| **E5. Move accuracy** (`experiments/turk_vs_stockfish.py`) | One random position (moves 5–40) from each of 200 real lichess games; Turk 0.5 s vs Stockfish depth 14 | eval correlation, same-move rate, centipawn loss (judged at depth 12) |

All experiments ran on one laptop; the scripts are deterministic apart from Stockfish's own move choice and machine load.

---

## 7. Results & Comparative Analysis

### 7.1 Search efficiency (E1)

**Benchmark summary.** Nodes at each depth (times in brackets) for the three instance sizes: the small one (start position), the medium one (Italian, quiet middlegame) and the large one (hanging queen, tactical middlegame).

| Position | Search version | d = 3 | d = 4 | d = 5 |
|---|---|---|---|---|
| Start (b = 20) | Minimax | 9,323 (0.68 s) | 206,604 (18.1 s) | – |
| | Alpha-beta | 775 | 3,300 (0.25 s) | 43,670 (3.6 s) |
| | + Move ordering | 629 | 2,228 (0.16 s) | 28,005 (2.3 s) |
| | + Quiescence | 634 | 2,422 | 22,795 |
| | + Transposition table | 634 | 2,301 (0.27 s) | **17,988 (1.9 s)** |
| Italian (b ≈ 32) | Minimax | 32,072 (3.3 s) | 1,040,115 (103 s) | – |
| | Alpha-beta | 4,465 | 14,919 (1.3 s) | 234,933 (22.1 s) |
| | + Move ordering | 2,099 | 7,716 (0.75 s) | 71,094 (7.3 s) |
| | + Quiescence | 4,114 | 24,763 | 156,075 |
| | + Transposition table | 4,114 | 22,814 (2.7 s) | **131,702 (16.1 s)** |
| Hanging queen | Minimax | 27,750 (2.8 s) | 1,004,962 (94 s) | – |
| | Alpha-beta | 2,956 | 58,324 (5.1 s) | 376,168 (31.4 s) |
| | + Move ordering | 1,138 | 12,840 (1.1 s) | 49,124 (4.1 s) |
| | + Quiescence | 2,719 | 17,108 | 81,447 |
| | + Transposition table | 2,719 | 16,547 (1.9 s) | **72,034 (7.6 s)** |

![Nodes searched vs depth (log scale)](figures/fai_nodes_vs_depth.png)

![Run time vs depth (log scale)](figures/fai_time_vs_depth.png)

![Pruning efficiency at depth 4](figures/fai_pruning_efficiency.png)

**Observations.**

- Minimax grows by a factor of about 21–32 per ply, its measured branching factor. Alpha-beta with ordering grows by about 6–7 per ply on average (geometric mean over depths 1–5), approaching the theoretical best case of √b ≈ 4.5–5.7; the gap is the cost of imperfect ordering.
- At depth 4, alpha-beta alone searches 1.4–5.8% of minimax's nodes, and with ordering 0.7–1.3%. Ordering helps most where there is a clear best capture: in the hanging-queen position it removes a further 78% of alpha-beta's nodes, because MVV-LVA tries "capture the queen" first.
- **Quiescence adds nodes but changes the answer.** In the Italian position it raises depth-4 nodes from 7,716 to 24,763, and the choice becomes stable: without quiescence the best move flips between d5, Qf6 and Nf6 as depth changes, while with quiescence it is Nf6 at every depth. It is a correctness improvement, not a speed one.
- The transposition table saves 21% at depth 5 in a one-shot search, and **57% across iterative deepening** (131,318 → 56,767 nodes to reach depth 6 in 2 s, same best move), because each deeper iteration re-visits positions stored by the previous one.
- With the full engine, 0.1 s reaches depth 3, 0.5 s depth 4 and 1.5 s depth 5 in the start position. Throughput is 10,000–14,000 nodes per second.

### 7.2 Baselines (E3)

| Match | Result |
|---|---|
| Greedy (1 ply) vs random | Greedy 4–0 |
| Turk (depth 3) vs greedy | Turk 4–0 |
| Turk (0.3 s) vs Stockfish 1320 | Turk 3–0 (ACPL 54.8) |
| Turk (1.0 s) vs Stockfish 1320 | Turk 2–0, plus 1 further win in a separate run (ACPL 14.2) |

### 7.3 Playing strength vs Stockfish (E4)

![Turk vs Stockfish ladder](figures/fai_strength_ladder.png)

| Turk level (time / move) | vs 1320 | vs 1600 | vs 1900 | vs 2200 | Total W-D-L | **Rating** | 95% range | Turk ACPL | Elo predictor (moves only) |
|---|---|---|---|---|---|---|---|---|---|
| 1 (0.1 s) | 5-1-0 | 0-1-5 | 1-2-3 | 0-0-6 | 6-4-14 | **1540** | 1350–1725 | 59 | 1380 |
| 2 (0.5 s) | 5-1-0 | 2-1-3 | 3-1-2 | 2-0-4 | 12-3-9 | **1830** | 1645–2020 | 50 | 1460 |
| 3 (1.5 s) | 6-0-0 | 4-2-0 | 5-0-1 | 1-1-4 | 16-3-5 | **2050** | 1860–2250 | 37 | 1618 |

The rating is the R that maximises the likelihood of the observed results under Elo's expected-score formula E = 1 / (1 + 10^((R_opp − R)/400)), found by grid search; the 95% range contains every R whose log-likelihood is within 1.92 of the best. Each extra unit of thinking time buys roughly 200–300 Elo and a lower ACPL, which shows that deeper search finds genuinely better moves. Our ML Elo predictor, trained on human games, rates Turk 160–430 points lower (see Section 8).

### 7.4 Move quality vs Stockfish (E5)

![Turk vs Stockfish on 200 real positions](figures/fai_accuracy_vs_stockfish.png)

| Metric (200 positions, Turk 0.5 s) | Value |
|---|---|
| Correlation, Turk static eval vs Stockfish depth 14 | 0.76 |
| Correlation, Turk eval after 0.5 s search vs Stockfish | **0.95** |
| Turk plays Stockfish's exact move | **51%** |
| Moves losing 0 cp (judged by Stockfish) | 59% |
| Mean / median centipawn loss | 29 / 0 |
| Moves losing ≥ 200 cp | 3% |
| Mean depth reached | 3.2 plies |

---

## 8. Error Analysis & Scalability Bottlenecks

- **State-space explosion.** Minimax at depth 4 in a middlegame takes 100 s; depth 5 would take about 50 minutes. Even the full engine multiplies its work by about 6–7 per ply, so in Python each extra ply costs roughly 5–10× more time. This, not the algorithm, caps Turk at 4–6 plies.
- **Horizon effect beyond captures.** Quiescence resolves captures only. Threats such as checks, forks set up by quiet moves, and promotions beyond the horizon are still missed. This is the most likely source of the 3% of moves in E5 that lose 2+ pawns (inferred; not yet classified move by move).
- **Quiescence blow-up.** In capture-rich positions the capture-only tree can exceed the main tree (Italian depth 4: 24,763 vs 7,716 nodes). The 8-ply cap bounds the worst case.
- **Time-outs.** Before the mid-depth deadline fix, a single depth could run 3× past its budget (depth 6 from the start position alone took about 10 s). Now a move returns within its budget and the board is restored exactly (tested at 0.2 s and 1.0 s).
- **Memory.** The transposition table grows by one entry per searched interior node and is kept for a whole game; there is no replacement scheme. This is fine for a game at our speed (tens of thousands of entries), but it would be the first bottleneck in a faster engine.
- **Evaluation blind spots.** King safety looks only at shield pawns, not at attackers; there is no notion of piece coordination, outposts or tempo; and the weights are hand-set. Static-eval correlation with Stockfish is only 0.76, and the search does most of the work in raising it to 0.95.
- **Repetition.** The threefold-repetition check was removed from the evaluation for speed, so Turk can drift into repetitions while winning.
- **Measurement limits.** Six games per pairing gives ±190 Elo ranges. Stockfish's strength limiter is calibrated by its authors at longer time controls, and both engines share one laptop.

---

## 9. Interactive System Demonstration

The demo runs locally (`python website.py` → `http://localhost:8000`).

| Page | What it shows |
|---|---|
| **Play vs Turk** | Choose a time control, side and level; Turk moves on a real clock. The side panel shows Turk's depth reached, nodes searched, time used and score for every move, plus a live evaluation bar |
| **Turk vs Stockfish (arena)** | Watch Turk play Stockfish at any rating, Skill Level or full strength, or start a ladder that computes the maximum-likelihood rating live |
| **How Turk works** | Piece-square heatmaps, a minimax/alpha-beta tree, the nodes-per-depth charts above, and a *lab* where any FEN can be evaluated term by term, searched by all five search versions side by side, or followed depth by depth |
| **Game review** | Every move graded against Stockfish, with Stockfish's best move (green arrow) and Turk's choice (blue arrow) |
| **My games** | Every finished game saved as PGN with clocks and evaluations |

[Insert screenshot: Play vs Turk mid-game, with the search-stats panel visible]

[Insert screenshot: How Turk works → lab, five search versions compared on one position]

[Insert screenshot: Arena ladder results]

**Decision log for a sample run** (iterative deepening with transposition table, start position, 1.5 s budget, from `engine/benchmark.py`; the lab's "think depth by depth" view shows the same trace live):

| Depth | Best move | Score (cp) | Nodes at this depth | Elapsed |
|---|---|---|---|---|
| 1 | Nf3 | +54 | 21 | 0.002 s |
| 2 | Nf3 | 0 | 61 | 0.004 s |
| 3 | Nf3 | +54 | 533 | 0.06 s |
| 4 | Nf3 | 0 | 1,549 | 0.13 s |
| 5 | Nf3 | +44 | 11,682 | 1.03 s |

Depth 6 would not finish within the remaining budget, so Turk plays Nf3 from depth 5. The odd/even swing in the score is the usual effect of the last ply belonging to White or Black.

---

## 10. Conclusion & Future Work

Every optimisation in the classical alpha-beta pipeline paid off measurably and was verified not to change the result: pruning plus ordering removes about 99% of minimax's work at depth 4, the transposition table removes a further 57% across iterative deepening, and quiescence fixes concrete horizon-effect blunders at a cost in nodes. Built from scratch in Python, Turk plays at an estimated 1540–2050 Elo depending on thinking time and agrees with Stockfish on half of its moves.

**Real-world deployment challenges.** Python speed limits depth. A shared server would need per-user engine processes and a bounded transposition table. Strength labels must be backed by measurement; we label levels by thinking time and publish their measured ratings rather than claiming them in advance.

**Ethical implications.** A strong engine can be misused for cheating in online play. Turk is far below top engines and runs only locally, but the same concern applies to any chess AI; online platforms rely on fair-play detection for this reason. We use Stockfish (GPL-3.0) only as an external yardstick and credit it.

**Future work.** (1) Principal-variation search, null-move pruning and late-move reductions; (2) checks in quiescence; (3) tuning the evaluation weights automatically against Stockfish evaluations on our lichess positions; (4) an MCTS variant, the stretch goal from our proposal, compared head-to-head with alpha-beta; (5) a bitboard move generator, or porting the hot loop to a compiled language, to reach 6–8 plies; (6) more games per ladder pairing to narrow the rating ranges.

---

## References

Campbell, M., Hoane, A. J., Jr., & Hsu, F.-h. (2002). Deep Blue. *Artificial Intelligence, 134*(1–2), 57–83. https://doi.org/10.1016/S0004-3702(01)00129-1

Fiekas, N. (2024). *python-chess: A chess library for Python* (Version 1.11.2) [Computer software]. https://github.com/niklasf/python-chess

Knuth, D. E., & Moore, R. W. (1975). An analysis of alpha-beta pruning. *Artificial Intelligence, 6*(4), 293–326. https://doi.org/10.1016/0004-3702(75)90019-3

Lichess.org. (2026). *Lichess open database: Standard rated games, July 2026* [Data set]. https://database.lichess.org/

Russell, S., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.). Pearson.

Shannon, C. E. (1950). Programming a computer for playing chess. *Philosophical Magazine, 41*(314), 256–275. https://doi.org/10.1080/14786445008521796

Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science, 362*(6419), 1140–1144. https://doi.org/10.1126/science.aar6404

The Stockfish developers. (2025). *Stockfish* (Version 18) [Computer software]. https://stockfishchess.org/

Zobrist, A. L. (1970). *A new hashing method with application for game playing* (Technical Report No. 88). University of Wisconsin, Computer Sciences Department.
