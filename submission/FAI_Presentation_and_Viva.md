# Turk – FAI Final Presentation (15 min talk + 5 min demo + 5 min Q&A)

Slide order follows section 13 of the brief. Figures are in `figures/`. Each slide lists its content and a speaker note (about 70 seconds per slide).

---

### Slide 1 – Problem & motivation
- Build a chess-playing agent from scratch: search and evaluation are ours, python-chess supplies only the rules.
- Chess: 10^43–10^47 positions, branching factor 21–32 (measured), so exhaustive search is impossible.
- Why it matters: adversarial sequential decisions (negotiation, security games, multi-agent planning) share this structure.

*Note:* "We wanted to see how far the classical Unit 2 toolkit gets on a real game when every optimisation is measured, not assumed."

### Slide 2 – PEAS
Show the PEAS table (report §2.1) and the property line: fully observable · deterministic · sequential · discrete · static per move · two-agent zero-sum.

### Slide 3 – State space & operators
- State = placement + side to move + castling rights + en passant + clocks (FEN). Initial state = standard FEN.
- ACTIONS = legal moves (incl. castling, en passant, promotion); RESULT = make move; TERMINAL = mate / stalemate / draw rules.
- Utility ±(100,000 − ply) for mate, 0 for draws.

### Slide 4 – Knowledge representation: evaluation U(s)
- Material (100/320/330/500/900) + piece-square tables (two king tables) + pawn structure + king safety + mobility.
- Sanity: start = 0; queen up = +973.
- Show a PST heatmap from the "How Turk works" page.

### Slide 5 – Core algorithms
Ladder: random → greedy → minimax → alpha-beta → + MVV-LVA / killers → + quiescence → + iterative deepening → + Zobrist transposition table. Show the alpha-beta pseudocode (report §4.3).

### Slide 6 – Heuristic design & complexity
- Complexity table (report §4.4): minimax O(b^d); alpha-beta O(b^(d/2)) best case.
- "Admissibility" belongs to A*. Our equivalent guarantee is *pruning never changes the result*: alpha-beta = minimax, asserted in `test_search.py`.
- Counterexamples: horizon effect (Bxf7), the falsy-empty-TT bug, time overrun.

### Slide 7 – Experimental setup
Three benchmark positions (small: start; medium: Italian; large/tactical: hanging queen), depths 1–5; 72-game ladder vs Stockfish 18 at 1320–2200; 200 real lichess positions vs Stockfish depth 14.

### Slide 8 – Benchmark instances
Benchmark summary table (report §7.1, depth 4 and 5 columns).

### Slide 9 – Results: search efficiency
`fai_nodes_vs_depth.png` + `fai_pruning_efficiency.png`. Headline: at depth 4, ordered alpha-beta searches 0.7–1.3% of minimax's nodes; TT across iterative deepening −57%; 100 s → 2.7 s in the Italian position.

### Slide 10 – Results: playing strength
`fai_strength_ladder.png` + ladder table. Levels ≈ 1540 / 1830 / 2050 Elo (±190). Same move as Stockfish 51%; eval correlation 0.95 after 0.5 s.

### Slide 11 – Error analysis & scalability
Quiet-move horizon; quiescence blow-up in capture-rich positions; Python at 10–14k nodes/s caps depth at 4–6; TT has no replacement scheme; hand-set evaluation (static r = 0.76).

### Slide 12 – Conclusion, ethics, future scope
- Each optimisation was measured and verified as result-neutral.
- Ethics: engines enable online cheating; Turk runs locally; Stockfish is credited and used only as a yardstick.
- Future: PVS / null-move / LMR, checks in quiescence, automatic evaluation tuning, MCTS comparison, compiled move generator.

### Live demo (5 min) – script
1. `python website.py` → localhost:8000.
2. **Play vs Turk**, level 2, 3|2: play 5–6 moves and point at the depth, nodes and time panel.
3. **How Turk works → lab**: paste a FEN the examiner suggests (or a random one); run "compare searches" to show the five versions' node counts with the same score; run "think depth by depth".
4. **Arena**: start Turk level 1 vs Stockfish 1320 and let it run in the background.
5. Open a finished game in **Game review** (green = Stockfish's best move, blue = Turk's).

Fallback if the website fails: `python main.py` (pygame board, Play vs Turk).

---

## Viva preparation (individual questions, section 12 of the brief)

| Likely question | Short answer |
|---|---|
| Branching factor? | 20 at the start, about 30–35 in middlegames; measured 21–32 effective from minimax node counts. |
| Is minimax complete / optimal? | Complete on a finite depth-limited tree; optimal against an optimal opponent *with respect to U at depth d*, not the true game value. Time O(b^d), space O(bd). |
| Why does alpha-beta give the same answer? | It skips only branches that cannot affect the root value: once α ≥ β, the opponent would never allow that line. Knuth & Moore 1975; asserted in `test_search.py`. |
| Best and worst case of alpha-beta? | Best O(b^(d/2)) with perfect ordering; worst O(b^d) with the worst ordering. Ours: about 6–7 per ply vs b ≈ 30. |
| Is your heuristic admissible / consistent? | Those are A* properties for path-cost heuristics. U(s) estimates a game value and is not a bound. What we prove instead is that pruning, ordering and the TT never change the minimax result. |
| Horizon effect? | Bxf7 at depth 1 looks +259 because the recapture is past the horizon; quiescence searches captures until quiet and rejects it. |
| Why stand-pat? | The side to move may decline to capture; it gives a lower bound and lets most quiet positions return immediately. |
| What does the TT store and when is it trusted? | Depth, score, flag (exact / lower / upper) and best move; used only if stored depth ≥ needed depth and the flag fits the α-β window. |
| Why Zobrist hashing? | XOR of random 64-bit keys: cheap, fixed size, incrementally updatable, negligible collisions. |
| Cycles / repetitions? | Positions can repeat along a search path, but the depth limit guarantees the search terminates, and the TT recognises transpositions. Threefold detection was removed from the evaluation for speed (a known limitation). |
| Dead ends? | No legal moves = terminal: mate (±(100,000 − ply)) or stalemate (0). |
| Why measure against Stockfish? | A calibrated opponent gives a number with a confidence range instead of "it plays okay". |
| How was the rating computed? | Maximum-likelihood R under E = 1/(1+10^((R_opp − R)/400)); 95% range = log-likelihood within 1.92 of the best. |
| Who wrote what? | [Each member: name the files/sections you wrote and be ready to walk through them.] |
