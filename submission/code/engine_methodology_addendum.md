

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
