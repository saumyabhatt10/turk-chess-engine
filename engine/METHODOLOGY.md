# Turk Engine: Methodology

This explains what the FAI engine does and why, step by step, for presenting to the evaluators. It is updated as each step in `ENGINE_PLAN.md` is built. `elo/METHODOLOGY.md` covers the ML side.

Everything here uses `python-chess` only for rules (legal moves, check/mate detection, FEN). Search and evaluation are our own code (`engine/evaluation.py`, `engine/search.py`).

---

## 1. Baselines (`search.py`: `random_move`, `greedy_move`)

The performance floor the real engine is measured against:
- **`random_move`** picks uniformly among the legal moves python-chess generates. No chess knowledge at all.
- **`greedy_move`** tries every legal move, evaluates the position it leads to (see §2), and keeps the best one. It looks only one ply ahead and never considers the opponent's reply, so it walks into simple traps (e.g. taking a poisoned pawn).

## 2. Evaluation function U(s) (`evaluation.py`: `evaluate`)

Scores a position in centipawns (1 pawn = 100) from White's point of view, built from five layers, each one a simple, well-known idea rather than anything tuned by machine learning:

1. **Material** — standard piece values (P 100, N 320, B 330, R 500, Q 900).
2. **Piece-square tables** — a per-square bonus/penalty for each piece type (e.g. knights are worth more in the centre than on the rim). Two separate king tables are used: one favouring a tucked-away king in the middlegame, one favouring a central, active king in the endgame, switched once the non-pawn material on the board drops below a threshold.
3. **Pawn structure** — doubled pawns (two of our pawns share a file) and isolated pawns (no friendly pawn on an adjacent file) are penalised; passed pawns (no enemy pawn can ever stop them with a pawn capture) get a bonus that grows sharply the closer they are to promoting.
4. **King safety** — counts how many of the three pawns that would normally shield a castled king are still in front of it. A cheap, pawn-only proxy; it does not look at piece attacks on the king.
5. **Mobility** — a small bonus per move available to a side, rewarding active pieces. We count *pseudo-legal* moves (moves following a piece's own movement rules) rather than fully legal ones (which also check the move doesn't leave the king in check): counting legal moves calls python-chess's legality filter on every candidate move, which turned out to be by far the slowest part of the whole evaluation — profiling showed it responsible for most of the time minimax spent per position. Pseudo-legal moves slightly over-count in pinned positions, a small and rare inaccuracy traded for a large speed-up in a feature that is already a minor part of the score.

Checkmate scores are offset by how many plies deep in the search they were found, so the search always prefers the *fastest* forced mate rather than being satisfied with any mate (this matters once the search looks several moves ahead). Draws (stalemate, insufficient material, 50-move rule) score exactly 0. We dropped python-chess's own `can_claim_threefold_repetition()` check: it re-scans the entire move history, and profiling showed it was by far the single most expensive call in the whole evaluation once called at thousands of search nodes. Threefold repetition is rare to actually matter within the few plies we search at this stage, and Step 8's transposition table (built on position hashes) will give us a natural, cheap way to notice repeated positions later.

**Sanity checks performed:** the start position scores 0 (perfectly symmetric). A position with White up a queen and nothing else different scores +973 (900 material + a small piece-square/mobility difference). A lone, undefended pawn is correctly flagged as isolated; a passed pawn's bonus grows from 0 (just off the start square) to 60 (one step from promoting).

## 3. Plain minimax (`search.py`: `minimax`, `minimax_root`)

Looks `depth` moves ahead for both sides: White's turns try to maximise the score, Black's turns try to minimise it (White's score, always from White's point of view, per §2). Written as two mirrored branches (maximise / minimise) rather than the more compact "negamax" form, to match how the algorithm is usually taught.

This is deliberately naive: it visits every node in the game tree up to the depth limit, with no pruning and no move ordering. It exists so we can measure the "exponential blow-up" the proposal asks for, and as a correctness reference for alpha-beta (below).

## 4. Alpha-beta pruning (`search.py`: `alpha_beta`, `alpha_beta_root`)

Identical tree shape to minimax, but tracks two bounds while searching: `alpha` (the best score the maximiser can already guarantee from another branch) and `beta` (the same for the minimiser). The moment `alpha >= beta` at a node, the rest of that node's moves are skipped — the other side would never let the game reach them anyway.

**Correctness check (`test_search.py`):** on three test positions (the start position, a midgame Italian-opening position, and a position with a hanging queen), alpha-beta is run alongside plain minimax at the same depth and asserted to return the **exact same score**. This is the theoretical guarantee from the proposal, demonstrated rather than assumed.

**Measured so far, at depth 3:**

| Position | Minimax nodes | Alpha-beta nodes | Reduction |
|---|---|---|---|
| Start position | 9,323 | 775 | 92% |
| Midgame (Italian) | 32,072 | 4,465 | 86% |
| Hanging-queen position | 27,750 | 2,956 | 89% |

No move ordering has been added yet (that is Step 5), so these numbers are with the *worst-case* ordering python-chess happens to generate moves in — Step 5's job is to make this reduction even bigger by searching the most promising moves first.

**Also checked:** `random_move` and `greedy_move` never return a move outside `board.legal_moves` (python-chess already guarantees legality; this just confirms our code doesn't break that). A real checkmate position (Fool's Mate) is detected correctly and has zero legal moves, so the search doesn't crash or imagine a move there.

## 5. Move ordering (`ordering.py`: `mvv_lva_score`, `KillerMoves`, `order_moves`; `search.py`: `alpha_beta_ordered`)

Alpha-beta only prunes a branch *after* it has found a move good enough to cause a cut-off, so searching the most promising moves first makes cut-offs happen sooner and prune more. Two cheap heuristics decide the order, used only to choose which move to try next — never to skip a move:

- **MVV-LVA ("Most Valuable Victim, Least Valuable Attacker")** — captures are tried first, ranked by the value of the piece being captured, with ties broken in favour of capturing with our cheapest piece (pawn takes queen before queen takes pawn).
- **Killer moves** — a *quiet* (non-capture) move that caused a cut-off at a given search depth in one branch is tried early the next time the search reaches that same depth in a different branch, since a strong positional move or check often stays strong across similar positions. We keep the 2 most recent killer moves per depth, a standard choice: enough to catch common cases, cheap to check.

**Correctness check:** `alpha_beta_ordered` is asserted to return the exact same score as plain `alpha_beta` on the same three test positions — ordering changes search *order*, never the *result*.

**Measured so far, at depth 3 (nodes beyond what plain alpha-beta already saved):**

| Position | Alpha-beta nodes | Ordered nodes | Further reduction |
|---|---|---|---|
| Start position | 775 | 629 | 19% |
| Midgame (Italian) | 4,465 | 2,099 | 53% |
| Hanging-queen position | 2,956 | 1,138 | 62% |

The hanging-queen position benefits most, which makes sense: MVV-LVA finds "capture the queen" immediately instead of eventually, so the search recognises the position is winning right away and prunes everything else.

## 6. Quiescence search (`search.py`: `quiescence`, `alpha_beta_quiescent`)

A search that stops dead at its depth limit can be fooled by the **horizon effect**: if the position right at the cutoff looks like "I just won a pawn", the search reports that as good even though the very next move (one ply past the cutoff) is "and now I lose a bishop back". Quiescence search fixes this without raising the depth limit everywhere (which would be slow): once the normal search runs out of depth, it keeps looking at **captures only** until none are left (a "quiet" position), then evaluates that instead.

It uses a **stand pat** score: the plain evaluation of the current position, standing in for "what if the side to move simply doesn't capture anything". If that alone is already good enough to cause a cut-off, quiescence stops immediately — most positions are not mid-exchange, so this keeps the extra search cheap on average. A safety cap (`MAX_QUIESCENCE_PLIES = 8`) limits how many extra capture-only plies are allowed, in case of an unusually long forced capture sequence.

**Demonstration (`test_search.py`):** a bare king-and-bishop-vs-king-and-pawns position where White's bishop can grab a pawn on f7, but Black's king immediately takes the bishop back — a bad trade once finished. Searched to depth 1 (one ply: just White's move, no reply yet):

| Search | Move chosen | Why |
|---|---|---|
| Plain alpha-beta (depth 1) | **Bxf7** (score +259) | Stops right after the capture — sees the free pawn, not the recapture. Fooled by the horizon effect. |
| Quiescence (depth 1) | a quiet king move (score +205) | Keeps searching through Black's recapture (a capture, so quiescence doesn't stop there), correctly judging Bxf7 as a loss once both sides' captures are played out. |

This is the textbook demonstration of why quiescence search matters: the *same* nominal search depth gives a materially different, more correct answer once tactical sequences are allowed to finish.

## 7. Iterative deepening with a time budget (`search.py`: `iterative_deepening_root`)

A fixed search depth is wrong for an actual game: too shallow and the engine misses things; too deep and it blows past the clock. Iterative deepening fixes both by searching depth 1, then depth 2, then depth 3, ..., stopping once the time budget is used up, and always keeping the **last depth that finished completely**. This makes the engine "anytime": whenever it's asked for a move, it has one ready, using however much time it was given to make that move as good as possible.

Two things carry over from one depth to the next, which is what makes re-searching at a deeper depth cheaper than starting from scratch each time:
- **Killer moves** (`ordering.py`) — one shared `KillerMoves` table across the whole iterative search, since a quiet move that caused a cut-off at depth 3 is still a good guess at depth 4.
- **The previous depth's best move** — tried first at the root of the next, deeper search (a new `preferred_move` parameter added to `order_moves`). It's the single best guess available, so trying it first tends to produce an early cut-off and prune more of the new tree. (This is a simplified version of what real engines call the "principal variation" — a full PV would also reorder *inner* nodes using a transposition table, which is Step 8.)

**A deliberate simplification, stated plainly:** the time budget is only checked *between* depths, not *during* one. A stricter implementation checks the clock from inside the search itself and unwinds early if time runs out mid-depth — more code, for a benefit that barely matters at the depths this engine reaches in a few seconds (see the measurements below). The trade-off: if a single depth happens to take a while, the search can finish a little after the budget. It never returns an unfinished depth's move, though — only a fully completed depth's result is ever kept, since a half-searched deeper result could easily be worse than what the previous, finished depth already found.

**Early stop on a proven mate:** if a depth's best score is a checkmate score, no deeper search can improve on "I can force mate" — searching further is wasted time — so the search stops immediately rather than using up the rest of the time budget.

**Tested (`test_search.py`):**
- On the start position with a 1-second budget, the search reaches depth 5 (19,286 total nodes) before the next depth would have overrun the budget.
- On a one-move back-rank mate (`Ra8#`), the search finds the mate at depth 1 and stops immediately instead of continuing to use the full 5-second budget given — confirming the early-mate-stop works.
- A near-zero time budget (0.0001s) still returns a legal move: at least depth 1 always completes, however little time is given.
- Depths searched are checked to be a plain, gap-free sequence (1, 2, 3, ...), confirming the loop structure itself is correct.

**Measured (start position, 3-second budget, outside the automated tests):** depth 1 in 0.002s, depth 2 in 0.004s, depth 3 in 0.041s, depth 4 in 0.135s, depth 5 in 1.2s, depth 6 in ~10s — illustrating both the branching-factor blow-up per ply and the "overrun on a slow depth" trade-off described above (depth 6 alone took longer than the whole 3-second budget, since the check happens only between depths).

## 8. Zobrist hashing and the transposition table (`hashing.py`; `search.py`: `alpha_beta_tt`, `iterative_deepening_tt_root`)

The same position can be reached by different move orders (1.Nf3 e5 2.e4 reaches the same board as 1.e4 e5 2.Nf3). Without noticing this, a search re-does the same work every time it reaches that position again. A **transposition table** is a cache from "position" to "what we already learned there", checked at the start of every search node before doing any work.

**Zobrist hashing** builds the cheap, fixed-size key the cache needs: one random 64-bit number is generated at start-up for every (piece type, colour, square) combination, one for the side to move, one per castling right, one per en-passant file. A position's hash is all of the numbers that apply to it, XORed together — cheap to compute, and (though we don't take advantage of this yet) cheap to update incrementally after a single move rather than recomputed from the whole board.

Each table entry stores the depth it was searched to, its score, a **flag** (exact / lower bound / upper bound — because an alpha-beta cut-off means we sometimes only learn a bound on a position's value, not its exact score, the same idea as alpha and beta themselves), and its best move (reused as a move-ordering hint even on a visit too shallow to reuse the score). A stored result is only trusted when it was searched at least as deep as the current query and its bound is tight enough for the current alpha/beta window — otherwise the search proceeds normally and stores a fresh entry afterward. Leaf nodes (depth 0, handled by quiescence search) are not cached, to keep the table's depth/flag bookkeeping simple — quiescence does its own internal bounding that doesn't map cleanly onto one score per position.

**A real bug caught while testing:** the first version of `alpha_beta_tt_root` built its default table with `tt or TranspositionTable()`. A brand-new, empty `TranspositionTable()` is falsy in Python (it defines `__len__`, which Python falls back on for truthiness when there's no `__bool__`, and an empty table's length is 0) — so passing in a fresh, real, empty table was silently discarded in favour of yet another throwaway one, and the caller's table stayed empty forever. Fixed by checking `is not None` instead of relying on truthiness. Worth remembering generally: never use `or` to supply a default for an object whose emptiness might make it falsy.

**Correctness check (`test_search.py`):** on the three standard test positions at depth 4, the TT-backed search returns the exact same score as the plain quiescent alpha-beta search, while visiting fewer or equal nodes.

**Measured, one-shot search at depth 4–5 on the start position:** depth 4: 2,422 → 2,301 nodes (71 cache hits, 557 entries stored); depth 5: 22,795 → 17,988 nodes (21% fewer, 282 hits). The benefit grows with depth, since deeper searches revisit far more transposed positions.

**Measured where it matters most — iterative deepening with a shared table across depths, 2-second budget on the start position:** without a table, 131,318 total nodes to reach depth 6; with one shared table across all depths, the same depth 6 and the same best move took only 56,767 nodes (2,668 hits, 8,779 entries) — **57% fewer nodes for an identical result.** This is the table's real payoff: a position re-searched at a deeper iteration, or reached by a transposed move order within the same search, is looked up instead of recomputed.

---

## 9. Strength benchmarking (`matches.py`)

Everything up to Step 8 built the engine; this step plays it against things with a *known* strength, so the report has real numbers instead of "it seems to play okay". `matches.py` is independent of `elo/` (per `ENGINE_PLAN.md`'s folder layout — the pygame app is what ties the two halves of the project together, not an import between them), so it re-implements the one piece of `elo/features.py` it needs (average centipawn loss) rather than importing it.

Every opponent — a baseline, Turk at any level, or Stockfish — is wrapped as the same simple shape: a function `board -> (move, info)`. `play_game` runs two of these against each other and checks every single move either side returns is actually in `board.legal_moves`, which is the project proposal's "zero illegal moves" requirement, enforced automatically rather than assumed. `play_series` repeats this over several games, alternating who plays White each time so neither player's move-order advantage skews the result.

**Baseline sanity checks (`test_matches.py`, cheap, no Stockfish needed):** greedy beats random 4-0 over a short series; a depth-3 Turk search beats greedy 4-0. This confirms each step actually made the engine stronger in practice, not just in theory — the same ordering the proposal's "baseline → advanced" structure expects.

**Stockfish-calibrated strength (`stockfish_player`, using `UCI_LimitStrength`/`UCI_Elo`):** Stockfish set to its own floor rating (1320 Elo) gives an opponent of *known* strength. Turk using iterative deepening (Step 7) with a transposition table (Step 8) was played against it at two time budgets:

| Turk's time budget | Result vs Stockfish @ 1320 Elo | ACPL (Stockfish depth-10 yardstick) |
|---|---|---|
| 0.3s/move | **3 wins, 0 draws, 0 losses** (3 games) | 54.8 |
| 1.0s/move | **2 wins** confirmed (a 3rd game was cut off by a time-boxed benchmarking session, not by Turk) + 1 further win measured separately | 14.2 |

Both budgets beat Stockfish's floor rating convincingly, and — exactly as expected — more thinking time produces much cleaner play: ACPL drops from 54.8 to 14.2 (lower is better; for comparison, `elo/METHODOLOGY.md` treats sub-20 ACPL as strong play) when Turk is given over 3x longer per move. This is good, consistent evidence that the search is working as designed: more depth genuinely finds better moves, not just different ones.

**Search efficiency, measured in these same games:** roughly 10,000-14,000 nodes/second in pure Python (matches the "a few thousand to a few tens of thousands" estimate in `ENGINE_PLAN.md`). At 1.0s/move this reaches depth 5-6 with the transposition table's help; at 0.3s/move, depth 4-5.

**Honesty about what's not yet measured:** this is a small number of games at one fixed Stockfish rating (1320, its floor), not a full tournament across many ratings — enough to establish "Turk clearly beats the weakest possible calibrated opponent and improves with more time", not yet enough to say precisely "Turk level N ≈ Elo X" across a range. A fuller sweep (more games, several `UCI_Elo` settings, and the "run our own Elo predictor on Turk's own moves" cross-check from `ENGINE_PLAN.md`'s strength-dial idea) is future work, not yet done.

## 10. Playing Turk on the pygame board (`elo/vs_turk.py`)

A third option on the live board's start screen, next to the existing time controls and "Review a pasted game": **"Play vs Turk"**. It reuses `elo/live_board.py`'s `Game`, `Analyzer`, drawing functions and `EloModel` completely unchanged — Turk's moves are pushed through the exact same `Game.play()` a mouse click would call, so Stockfish analyses them and the Elo model rates them exactly as it would a second human's moves. This is the same point made in Step 9's table above, just at the application level: **Stockfish keeps doing the rating; Turk only chooses moves.**

`TurkWorker` mirrors `Analyzer`'s own background-thread pattern (a `queue.Queue` of jobs, a daemon thread, a results queue polled from the main loop) so the window never freezes while Turk searches — it calls `iterative_deepening_tt_root` with one transposition table kept for the whole game (not just one move), since positions a few plies apart within the same game often recur.

The flow: pick a time control (reusing the existing chooser, since the Elo model needs a speed category just like a human-vs-human game) → pick a side → pick one of 4 levels, currently labelled by *thinking time* (0.1s / 0.5s / 1.5s / 3s per move) rather than by a claimed Elo rating, since Step 9's calibration data so far covers only Stockfish's floor rating — honest labelling until a fuller benchmark exists to back a specific number per level.

Not yet built, both from `ENGINE_PLAN.md`'s strength-dial section: calibrating each level's rating against a *range* of Stockfish ratings, and running the Elo predictor on Turk's own games to cross-check that calibration.

## 11. Time management for real games (`search.py`: `time_budget`, `stop_mid_depth`)

The first blitz game against Turk at its top level showed a problem with Step 7's simplification ("the budget is only checked between depths"). A depth that started just before the deadline still ran to the end, and since each depth costs several times the previous one, a "3 seconds" move could take far longer. Turk also ignored its own clock, so in a 3+0 game it spent the same time per move whether it had 2 minutes left or 10 seconds.

Two changes, used by both the website and the pygame Play vs Turk:

1. **Stop mid-depth.** `iterative_deepening_tt_root(..., stop_mid_depth=True)` gives every depth after the first a deadline. `alpha_beta_tt` checks the clock at each node and raises `SearchTimeout` once it passes; the search undoes the moves it had made on the board and plays the move of the last depth that *finished*. Depth 1 always completes, so there is always a legal move. Entries already stored in the transposition table during the abandoned depth stay valid (each one was fully searched below its node), so they still help the next move.
2. **Budget from the clock.** `time_budget(level_seconds, clock_seconds, increment)` = clock ÷ 30 + increment, never more than half the clock and never more than the level's thinking time. With plenty of time Turk thinks as long as its level allows; low on time it speeds up, like a person.

**Check (`test_search.py`: `check_stop_mid_depth`):** with 0.2 s and 1.0 s budgets on the Italian position, the search returns in 0.20 s and 1.00 s (before the fix a single depth there could take several seconds), the move is legal, the board is unchanged afterwards, and the budget formula gives the expected values.

The rules for the clock itself also follow lichess now on the website: the clocks start after both players' first moves, and those first moves get no increment, so saved games' `[%clk]` values look like the training data's.

## 12. The website (`server/app.py`, `web/`)

The pygame app's features moved to a local website (see `WEBSITE_PLAN.md`). Turk is unchanged apart from Step 11: the Python server calls `iterative_deepening_tt_root` for every move, keeping one transposition table per game as before. The "How Turk works" page shows this document's measurements as charts. Its node counts come from `engine/benchmark.py`, which re-measures every search at every depth on the three test positions and saves `results/engine_benchmark.json`. The page also has a "lab" where any position can be evaluated (split into Turk's five evaluation parts), searched by all five search versions side by side, or thought about by Turk depth by depth.

## 13. Turk vs Stockfish (`experiments/ladder.py`, `experiments/turk_vs_stockfish.py`, the website's arena)

Step 9 left "a fuller sweep across several Stockfish ratings" as future work. This is it.

**The ladder.** Turk (levels 1-3) plays Stockfish 18 limited to fixed ratings (`UCI_LimitStrength` + `UCI_Elo`: 1320, 1600, 1900, 2200), several games per pairing with colours alternating, Turk at its level's time per move and Stockfish at 0.1 s per move. Games longer than 200 half-moves count as draws. Turk's rating per level is the value R that makes the observed results most likely under Elo's formula (expected score E = 1 / (1 + 10^((R_opponent − R)/400)); win = 1, draw = 0.5, loss = 0), found by a grid search over 400-3600; the 95% range is every R whose log-likelihood is within 1.92 of the best (the likelihood-ratio rule). After each game, Stockfish (depth 10) analyses it and our Elo predictor estimates Turk's rating from its moves alone (no clock in these games, so clock features are filled with typical values), so the two ways of rating Turk can be compared. Results: `results/arena/ladder-main.json`, summarised on the "How Turk works" page.

**Caveats:** a handful of games per pairing gives wide ranges; Stockfish's limiter is calibrated by its authors at longer time controls, so at 0.1 s a move it may not play exactly at its nominal rating; Turk runs on the same laptop, so a busy machine makes it search less deep.

**Accuracy on real positions.** `turk_vs_stockfish.py` takes one random position (move 5-40) from each of 200 real lichess games and compares Turk with Stockfish: Turk's static evaluation vs Stockfish's depth-14 evaluation (correlation), Turk's chosen move after a 0.5 s search vs Stockfish's (agreement), and how many centipawns Turk's move gives away compared with Stockfish's best (judged by Stockfish at depth 12). Results: `results/turk_vs_stockfish.json`.

**The arena (website).** Watch Turk play Stockfish live at any rating, Skill Level, or full strength, on a real clock. Both engines use the same time rule as Turk (clock ÷ 30 + increment; Turk capped by its level, Stockfish at 3 s), so neither gets more thinking time by default. Finished games save to My games and can be opened in Game review.

**Results (`results/arena/ladder-main.json`, 72 games, 6 per pairing; `results/turk_vs_stockfish.json`, 200 positions):**

| Turk level | Rating from results vs Stockfish | 95% range | Turk ACPL | Elo predictor (moves only) |
|---|---|---|---|---|
| 1 (0.1 s) | 1540 | 1350-1725 | 59 | 1380 |
| 2 (0.5 s) | 1830 | 1645-2020 | 50 | 1460 |
| 3 (1.5 s) | 2050 | 1860-2250 | 37 | 1618 |

- Each level's thinking time buys a clear jump in strength, as the ACPL already suggested.
- Our Elo predictor rates Turk 160-430 points below its results. Likely reasons: it was trained on human games between similar ratings, it judges moves by human standards, and these games have no clock (clock features get typical values). This matches the 1755 vs 1125 game: the predictor is not a reliable judge of engines.
- On 200 real positions, Turk's plain evaluation correlates 0.76 with Stockfish's; after a 0.5 s search (3.2 half-moves deep on average) 0.95. Turk picks Stockfish's exact move 51% of the time, loses 29 centipawns per move on average (median 0) and drops 2+ pawns on 3% of moves.



---

## 14. Results summary and theory for the final report (`submission/`)

The final FAI report, slides and viva notes are in `submission/` (`FAI_Final_Report.docx/.pdf`, `FAI_Presentation.pptx`, `FAI_Presentation_and_Viva.md`). The charts are in `submission/figures/fai_*.png` and are rebuilt from `results/` by `submission/code/figs.py`. This section collects what the team needs to explain them.

### 14.1 Benchmark summary (`results/engine_benchmark.json`)

Nodes searched (time in brackets) for the three benchmark positions. Start = small instance (b = 20), Italian = medium (quiet middlegame, b ≈ 32), hanging queen = large (tactical).

| Position | Search version | d = 3 | d = 4 | d = 5 |
|---|---|---|---|---|
| Start | Minimax | 9,323 | 206,604 (18.1 s) | – |
| | Alpha-beta | 775 | 3,300 | 43,670 |
| | + Move ordering | 629 | 2,228 | 28,005 |
| | + Quiescence | 634 | 2,422 | 22,795 |
| | + Transposition table | 634 | 2,301 (0.27 s) | 17,988 (1.9 s) |
| Italian | Minimax | 32,072 | 1,040,115 (103 s) | – |
| | Alpha-beta | 4,465 | 14,919 | 234,933 |
| | + Move ordering | 2,099 | 7,716 | 71,094 |
| | + Quiescence | 4,114 | 24,763 | 156,075 |
| | + Transposition table | 4,114 | 22,814 (2.7 s) | 131,702 (16.1 s) |
| Hanging queen | Minimax | 27,750 | 1,004,962 (94 s) | – |
| | Alpha-beta | 2,956 | 58,324 | 376,168 |
| | + Move ordering | 1,138 | 12,840 | 49,124 |
| | + Quiescence | 2,719 | 17,108 | 81,447 |
| | + Transposition table | 2,719 | 16,547 (1.9 s) | 72,034 (7.6 s) |

**How to read it:**
- **Effective branching factor.** Minimax grows by about 21 per ply from the start position and about 32 in the middlegames (the 4th root of the depth-4 node count). Ordered alpha-beta grows by about 6–7 per ply on average (geometric mean over depths 1–5), approaching the theoretical best case of √b ≈ 4.5–5.7. The gap is the cost of imperfect move ordering.
- **Pruning efficiency at depth 4.** Alpha-beta alone searches 1.4–5.8% of minimax's nodes; with ordering, 0.7–1.3%. Ordering helps most in the hanging-queen position (−78% vs plain alpha-beta), because MVV-LVA tries "take the queen" first.
- **Quiescence adds nodes but fixes the answer.** Without it, the Italian position's best move flips between d5, Qf6 and Nf6 as depth changes; with it, the move is Nf6 at every depth.
- **The transposition table** saves 21% at depth 5 in a one-shot search and 57% across iterative deepening (§8).
- **Sample decision log** (full engine, start position, 1.5 s): depth 1 Nf3 +54 (21 nodes), depth 2 Nf3 0 (61), depth 3 Nf3 +54 (533), depth 4 Nf3 0 (1,549), depth 5 Nf3 +44 (11,682, 1.03 s). Depth 6 cannot finish in the remaining time, so Turk plays Nf3. The score alternates because the last ply belongs to White at odd depths and to Black at even ones.

### 14.2 Formal properties (for the viva)

| Algorithm | Complete? | Optimal? | Time | Space |
|---|---|---|---|---|
| Minimax, depth d | yes (finite tree) | yes, with respect to U at depth d, against an optimal opponent | O(b^d) | O(bd) |
| Alpha-beta | yes | same value as minimax | O(b^(d/2)) best case, O(b^d) worst | O(bd) |
| + ordering / TT | yes | same value | closer to the best case | + killers O(d), table |
| + quiescence | yes (capped at 8 plies) | same as alpha-beta on the capture-resolved tree | grows with the number of captures | O(b(d+8)) |
| + iterative deepening | yes (anytime) | the deepest completed depth | ≈ b/(b−1) × the last depth | O(bd) |

**"Is your heuristic admissible / consistent?"** The brief asks this, and it is the most likely viva trap. Admissibility and consistency are properties of path-cost heuristics in A*: h(n) must never over-estimate the remaining cost. Minimax has no path cost, and U(s) estimates a game value without bounding it, so the properties are not defined here. The guarantee that matters in adversarial search, and the one we prove and test, is that **pruning never changes the result**:
1. Alpha-beta returns the minimax value (Knuth & Moore, 1975); `test_search.py` asserts identical scores on every test position.
2. Move ordering only changes the order in which moves are searched, never the set of moves; the benchmark returns the same move and score at every depth with and without it.
3. A TT entry is reused only when it was searched at least as deep and its bound type (exact / lower / upper) is valid for the current α-β window.

**Counterexamples found while building** (the brief asks for these): the horizon effect (Bxf7, §6), pseudo-legal mobility over-counting pinned pieces (§2), the falsy empty-table bug (§8), and the time overrun (§11).

### 14.3 Error analysis and scalability limits

- **State-space explosion:** minimax at depth 4 in a middlegame takes 100 s; depth 5 would take about 50 minutes. Even the full engine multiplies its work by about 6–7 per ply, and at 10,000–14,000 nodes/s in Python this caps Turk at 4–6 plies.
- **Quiet-move horizon:** quiescence resolves captures only, so checks and quiet forks just past the horizon are missed. This is the likely (not yet verified move by move) source of the 3% of moves that lose 2+ pawns against Stockfish.
- **Quiescence blow-up:** in capture-rich positions the capture tree can be larger than the main tree (Italian, depth 4: 24,763 vs 7,716 nodes); the 8-ply cap bounds it.
- **Memory:** the TT keeps an entry per searched interior node for the whole game with no replacement scheme. This is fine at our speed, but it would be the first bottleneck in a faster engine.
- **Evaluation blind spots:** king safety is pawn-only; there is no piece coordination; the weights are hand-set; threefold repetition is not checked in the search. The static evaluation correlates only 0.76 with Stockfish, and search raises this to 0.95.

### 14.4 Ladder totals (`results/arena/ladder-main.json`)

| Level | vs 1320 | vs 1600 | vs 1900 | vs 2200 | Total W-D-L |
|---|---|---|---|---|---|
| 1 (0.1 s) | 5-1-0 | 0-1-5 | 1-2-3 | 0-0-6 | 6-4-14 |
| 2 (0.5 s) | 5-1-0 | 2-1-3 | 3-1-2 | 2-0-4 | 12-3-9 |
| 3 (1.5 s) | 6-0-0 | 4-2-0 | 5-0-1 | 1-1-4 | 16-3-5 |

**Naming:** the proposal called the engine "ChessMind"; the code, website and report call it "Turk". Mention the rename if the examiners compare the report with the proposal.
