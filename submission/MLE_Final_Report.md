---
title: "Predicting a Chess Player's Rating from a Single Game"
subtitle: "ECSCI24302 – Machine Learning Essentials · Final Project Report"
---

| | |
|---|---|
| **Course** | ECSCI24302 – Machine Learning Essentials |
| **Project** | Elo prediction from one rated game (regression), part of the "Turk" chess application |
| **Team** | Namra Shah (2410111156) · Kalp Joshi (2410111906) · Saumya Bhatt (2410111902) |
| **Instructor** | [Instructor name] |
| **Code** | [Repository / notebook URL] |
| **Submission date** | [DD Month 2026] |

---

## Abstract

Online chess ratings take dozens of games to settle, yet a strong player can often guess an opponent's strength from a single game. We test whether a machine-learning model can do the same: given one rated game, predict each player's lichess rating from *how they played*. From the Lichess Open Database for July 2026 (89.3 million games) we built a rating-balanced sample of 517,004 engine-analysed games in the five most played time controls, giving 1,034,008 player-game rows. For each row we engineered 32 features describing move quality by game phase (centipawn loss, near-best-move rate, lichess's blunder/mistake/inaccuracy marks), playing style, time management and game context. The opponent's rating was deliberately excluded because lichess pairing makes it a near copy of the target.

We compared a mean baseline with linear regression, ridge regression, a random forest and gradient boosting, using a train/test split by game so both players of a game always fall on the same side, and tuned hyperparameters with 3-fold grouped cross-validation on the training data only. Gradient boosting performed best, with a test MAE of **277.6 Elo** and R² = **0.669** on all time controls, against 526 Elo for the baseline. Slower games are easier to rate (rapid 257 vs bullet 296 MAE). Opening accuracy is by far the strongest signal (39% of the model's gain), followed by the opponent's accuracy and time use. Errors are smallest between 1400 and 2000 and grow at the extremes, a regression-toward-the-mean effect that more data does not fix: the learning curve is flat beyond 300,000 rows. The model rates human players sensibly in a live web demo, but underrates chess engines by 160–430 points, a limitation we explain as a shift away from the human games it was trained on.

---

## 1. Introduction

Ratings such as Elo summarise a player's strength from game results, but they need many games to converge and say nothing about *why* a player is rated where they are. A model that estimates strength from the moves themselves is useful for new or returning players, for checking whether a result was a fluke, and as an explainable coaching tool ("your opening play is that of a 1300 player"). This report follows the full pipeline: data acquisition, quality checks, EDA, preprocessing, feature engineering and selection, baseline, three or more models with tuning, evaluation on an untouched test set, error analysis, interpretation and a live demonstration.

## 2. Problem Statement and Motivation

**Problem.** Given the moves of one rated standard chess game, with engine evaluations and clock times, predict the lichess rating of each player.

| Item | Definition |
|---|---|
| Unit of prediction | one player in one game (each game gives two rows) |
| Inputs | features computed from that player's moves, evaluations and clock, plus game context and the opponent's move quality |
| Target | `elo`: the player's lichess rating at game time, an integer from 400 to 3468 |
| Task | supervised **regression** |
| Expected outcome | an estimate with an average error well below the baseline's, plus an explanation of which aspects of play drive it |

**Motivation.** A single-game rating estimate powers our application's "Elo predictor" and game-review pages, where a user plays our chess engine or pastes any game and receives an estimate for both players with the reasons behind it.

## 3. Dataset Description and Source

| Item | Value |
|---|---|
| Name | Lichess Open Database, standard rated games, July 2026 |
| Source / link | Lichess.org, https://database.lichess.org/ |
| File | `lichess_db_standard_rated_2026-07.pgn.zst` (29 GB compressed PGN) |
| Size | 89,288,421 games |
| Licence | Creative Commons CC0 (public domain) |
| Fields per game | Event, Site (game id), White/BlackElo, White/BlackRatingDiff, Result, TimeControl, Termination, ECO, Opening, dates, and movetext with `[%eval]` and `[%clk]` comments |

**Why this source.** Kaggle's chess datasets hold 2,000–60,000 games, usually without per-move clock times or engine evaluations, and chess.com offers no bulk download. Lichess publishes the complete, official game record under CC0. Kaggle hosts several subsets of this same database, so the source is public and well known. [Team: confirm the instructor approved this source, since the brief asks for Kaggle or UCI.]

**Dataset summary** (whole file, counted by `dataset_stats.py`):

| Property | Value |
|---|---|
| Games with both ratings, time control and opening | 100% |
| Games with rating changes | 99.04% (860,037 missing) |
| Games with Stockfish evaluations (`[%eval]`) | ≈ 10.4% (measured on the first 200,000 games) |
| Results | White 49.4%, Black 46.2%, draw 3.8%, unfinished 0.5% |
| Terminations | normal 67.4%, time forfeit 31.8%, abandoned 0.75% |
| Ratings | median ≈ 1658; middle 80% between 1114 and 2147 |
| Time controls | 1,042 distinct; the top five (60+0, 180+0, 300+0, 600+0, 180+2) cover 79.5% of games |

![Top time controls](figures/mle_time_controls.png)

**Modelling dataset** after filtering and sampling (Section 5): 517,004 games → 1,034,008 rows × 34 columns (1 id, 1 target, 32 candidate features).

## 4. Data Understanding and EDA

### 4.1 Variables

| Type | Columns |
|---|---|
| Identifier | `game_id` (used only to keep a game's two rows together) |
| Target | `elo` (integer) |
| Categorical | `time_control` (5 values), `eco` (opening code, 499 values → 50 families) |
| Binary | `is_white`, `lost_on_time`, `won_on_time` |
| Numeric, move quality | `acpl`, `median_cpl`, `accuracy`, `near_best_rate`, `acpl_opening`, `acpl_middlegame`, `acpl_endgame`, `inaccuracy_rate`, `mistake_rate`, `blunder_rate` |
| Numeric, style | `moves`, `plies`, `capture_rate`, `check_rate`, `castled_move` |
| Numeric, time | `time_per_move`, `time_per_move_std`, `time_first10`, `time_trouble_rate`, `clock_left_end`, `base_time`, `increment` |
| Numeric, context | `score`, `opp_acpl`, `opp_accuracy`, `opp_blunder_rate`, `opp_mistake_rate` |

### 4.2 Data quality

| Check | Finding | Action |
|---|---|---|
| Missing values (raw dump) | 0.96% of games lack rating changes; 89.6% lack engine evaluations | filtered out (Section 5) |
| Missing values (features) | `acpl_endgame` missing in 510,757 rows (49.4%) because the game ended before move 31; `acpl_middlegame` in 3,324 rows (0.3%) | structurally missing, not errors: median imputation inside the pipeline (Section 5) |
| Duplicates | 0 duplicate rows; 0 duplicate (game, colour) pairs | none needed |
| Invalid / inconsistent entries | unfinished games (`*`), abandoned or rules-infraction terminations, games under 20 plies | filtered out |
| Data types | all numeric features numeric; `eco` and `time_control` strings | encoded (Section 5) |
| Outliers | heavy right tails: 6.2% of `acpl_opening` values and 4.5% of `acpl_middlegame` values are IQR outliers; `acpl_middlegame` reaches 2,000 (a +1000 → −1000 swing); `clock_left_end` reaches 50× the base time in a handful of rows (long increments) | kept: they are genuine blunders and real games, and tree models are robust to them; centipawn evaluations were already capped at ±1000 at extraction |
| Provisional ratings | 420,167 games in the dump have a White rating of exactly 1500, lichess's default for new accounts | mitigated by balanced sampling, which caps each band at 5,000 games per time control |

### 4.3 Univariate analysis

![Rating distribution](figures/mle_rating_distribution.png)

The natural rating distribution is bell-shaped around 1650. A model trained on it learns that guessing about 1650 is usually close and rarely predicts extreme ratings. The balanced sample is nearly flat from 700 to 2500 (target mean 1664, SD 614), so the model sees enough strong and weak players.

Feature summaries (balanced sample): mean ACPL 60.9 (median 53.8), mean accuracy 87.6%, near-best-move rate 0.45, 13.2% of rows lost on time, median game length 31 moves per player.

### 4.4 Bivariate analysis

![Key features vs rating](figures/mle_features_vs_rating.png)

![Correlation of each feature with rating](figures/mle_correlations.png)

- **Opening accuracy separates players most.** Mean rating falls from 2142 in the lowest fifth of opening ACPL to 1144 in the highest (r = −0.51), and the relationship flattens above 2300, where everyone plays the opening nearly perfectly.
- **The opponent's play predicts your rating** (r = −0.43 for opponent ACPL), because lichess pairs players of similar strength.
- **Time use:** stronger players spend a smaller share of their clock on opening moves (r = −0.24), and the effect fades above 2000.
- **Non-linear patterns:** most curves are steep at low ratings and flat at high ones, an early sign that tree models will beat linear ones.
- **Little signal:** `is_white` (r = 0.00) and `score` (r = 0.01). Ratings are balanced within a game, so winning says little about the absolute level.

![Redundancy among candidate features](figures/mle_redundancy_heatmap.png)

Several candidate features are near-duplicates: `plies` = 2 × `moves` (r = 1.00), `accuracy` vs `acpl` (r = −0.88), and the four opponent statistics (|r| up to 0.88). This drives the feature selection in Section 6.

## 5. Data Preprocessing

**Filtering (streaming, `prepare_data.py`).** A game is kept only if its time control is one of the top five, its termination is Normal or Time forfeit, its result is 1-0, 0-1 or ½-½, it has rating changes, it has engine evaluations, and it lasts at least 20 plies. The 29 GB file is read once as a stream, in 15 minutes.

**Rating-balanced sampling.** Each game goes into a bucket by time control × 100-point band of the players' average rating (bands clamped to 600–2800). Each bucket holds at most 5,000 games: 5 × 23 = 115 buckets and 517,004 games. All but 14 buckets reached the cap; the short ones are at the extremes (e.g. only 24 games at 2800+ in 300+0) because few such analysed games exist.

**Preprocessing pipeline** (scikit-learn `Pipeline` + `ColumnTransformer`, fitted on training data only):

| Step | Applied to | Why |
|---|---|---|
| Median imputation | numeric features | robust to the skewed CPL distributions; NaN here means "phase not reached", and the median is a neutral value |
| Standard scaling | numeric features, **linear models only** | regularisation and coefficient comparison need common units; trees are scale-invariant |
| One-hot encoding (`min_frequency = 20`) | `time_control`, `eco_group` | nominal categories; rare openings merged into one group |
| Outliers | kept (see 4.2) | genuine play; trees handle them and the CPL cap bounds them |

## 6. Feature Engineering and Feature Selection

**Engineering (`features.py`).** The movetext is parsed with regular expressions into SAN moves, annotation marks, evaluations (converted to centipawns from the mover's view, capped at ±1000, mate = ±1000) and clock times.

| Group | Features and construction |
|---|---|
| Move quality | Centipawn loss per move = max(0, eval_before − eval_after) from the mover's view. Aggregated as ACPL overall and **by phase** (moves 1–10, 11–30, 31+), median CPL, share of moves losing < 10 cp (`near_best_rate`), and lichess accuracy: win% = 50 + 50·(2/(1+e^(−0.00368208·cp)) − 1), accuracy = 103.1668·e^(−0.04354·Δwin%) − 3.1669 |
| Error counts | rates of `?!`, `?`, `??` per move |
| Style | capture rate, check rate, castling move, number of moves |
| Time | every time feature divided by the game's total time, so bullet and rapid are comparable: time per move, its standard deviation, time per opening move, share of moves in time trouble (< 10% of base time left), clock left at the end |
| Context | colour, score, lost/won on time, time control, opening family (first two ECO characters → 50 groups), and the **opponent's** ACPL |

**Leakage-driven exclusions.** The opponent's rating and both `RatingDiff` fields were never used. Lichess matchmaking makes the opponent's rating almost equal to the target, and our application's users play an engine that has no rating. The opponent's *move quality* is kept because it is visible in the game itself.

**Selection.** We removed one feature from every pair with |r| > 0.75 or an exact relationship (measured on 200,000 rows): `plies` (= 2 × `moves`), `acpl` (average of the phase ACPLs), `accuracy` (r = 0.88 with ACPL), `median_cpl` (r = 0.74 with `near_best_rate`), `opp_accuracy`, `opp_blunder_rate`, `opp_mistake_rate` (duplicates of `opp_acpl`), and `base_time`, `increment` (determined by `time_control`). A "loss ≥ 300 cp" rate was dropped earlier because it matched `blunder_rate` in 91% of rows. **Final set: 21 numeric + 2 categorical features.**

**Effect of selection** (full data): gradient boosting MAE 273.2 → 277.6 (+4 Elo) and R² 0.679 → 0.669. In exchange, every linear coefficient has a sensible sign (before selection `moves` = −266 and `plies` = +266 cancelled each other and `accuracy` had a negative weight), and importance is no longer split across copies of the same feature. We keep the reduced set because explainability is part of the product.

## 7. Machine Learning Methodology

**Split.** 80% train / 20% test **by game** (`GroupShuffleSplit`, seed 42): 827,206 training rows and 206,802 test rows. A row-wise split would put a game's White row in training and its Black row in testing; they share length, result and opponent statistics, so this would leak.

**Two set-ups.** Lichess keeps a separate rating per speed, so we train (a) one model on all time controls with the time control as a feature, and (b) one model per speed: bullet (60+0), blitz (180+0, 180+2, 300+0) and rapid (600+0).

**Metrics.** MAE in Elo is the headline: it is in the target's own unit and reads directly as "off by N points". RMSE penalises large misses, which matter for a user-facing estimate. R² allows comparison across groups whose spread differs. Accuracy-style metrics do not apply to a continuous target.

**Models.**

| Model | Why it is appropriate |
|---|---|
| Baseline: mean rating | the floor every model must beat |
| Linear regression | simplest real model; directly interpretable |
| Ridge regression | linear with an L2 penalty; stable under correlated features |
| Random forest (XGBoost, 300 parallel trees) | non-linear effects and interactions, low variance through averaging |
| Gradient boosting (XGBoost) | usually strongest on large tabular data; trained on GPU |

The libraries implement the learners (scikit-learn, XGBoost). The data pipeline, features, evaluation and analysis are our own code.

## 8. Baseline Model

The mean predictor gives test MAE **525.8**, RMSE 613.2 and R² 0.00 on all time controls (bullet 571.2, blitz 518.5, rapid 486.9). The baseline is weak by design: on a rating-balanced set, the mean is far from both ends.

## 9. Model Development

All models were trained on the full training split with the preprocessing pipeline above. Linear models train in under 5 s on CPU; on GPU the random forest takes 66 s and gradient boosting 10 s on all 827k rows.

| Model (all time controls) | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| Baseline (mean) | 525.8 | 613.2 | 0.000 |
| Linear regression | 336.4 | 416.6 | 0.538 |
| Ridge (α = 10) | 336.4 | 416.6 | 0.538 |
| Random forest | 306.1 | 382.9 | 0.610 |
| Gradient boosting | 277.6 | 352.8 | 0.669 |

## 10. Hyperparameter Tuning

Tuning used **3-fold `GroupKFold` cross-validation (grouped by game) on 60,000 training games (120,000 rows)**. The test split was not used. Ridge used a full grid; the tree models used a random search seeded at 42 that always includes the hand-chosen configuration as a reference. Random forest candidates were scored with 100 trees to save time and refitted with 300.

| Model | Search space | Configurations | Selected | CV MAE (± SD) |
|---|---|---|---|---|
| Ridge | α ∈ {0.01, 0.1, 1, 10, 100, 1000, 10000} | 7 (grid) | α = 10 (0.01–10 tie at 335.4) | 335.4 ± 0.9 |
| Random forest (100 trees in CV) | max_depth {8, 12, 16}, min_child_weight {5, 20, 50}, colsample_bynode {0.3, 0.5, 0.8} | 8 | depth 16, min_child_weight 5, colsample 0.8 | 307.2 ± 1.7 (hand-set: 312.4 ± 1.6) |
| Gradient boosting | n_estimators {400, 800, 1200}, learning_rate {0.03, 0.05, 0.1}, max_depth {6, 8, 10}, min_child_weight {5, 20, 50}, subsample {0.7, 0.8, 1.0}, colsample_bytree {0.6, 0.8, 1.0} | 10 | **kept hand-set**: 800 trees, lr 0.05, depth 8, min_child_weight 20, subsample 0.8, colsample 0.8 | 284.5 ± 1.1 (best found: 284.0 ± 1.0 with 1200 trees, lr 0.03, depth 8, mcw 5, subsample 0.7, colsample 0.6) |

**What tuning showed.**

- **Ridge:** the penalty does not matter below α = 10 and hurts above it. With 827k rows there is almost no variance to shrink, which confirms the ridge = linear result.
- **Random forest:** deeper trees with more features per split help clearly (CV 312.4 → 307.2). Refitted on the full training set with 300 trees, the tuned forest improves on the test set from **306.1 to 296.5** MAE.
- **Gradient boosting:** the hand-set configuration was already near the best. The best CV configuration is only 0.5 Elo better, half a standard deviation across folds, and needs 50% more trees. **Selection rule:** when two configurations are within one CV standard deviation, prefer the cheaper one, so we keep the hand-set model. Both were scored once on the test set as a check: 277.6 (kept) vs 277.8 (best CV), confirming the difference is noise. The decision was made from CV, before looking at these test numbers.
- Depth 10 boosting at a high learning rate overfits (CV 296.2), and a shallow 400-tree model underfits (287.1). The chosen depth 8 with lr 0.05 sits between the two.

## 11. Results and Model Comparison

**Final comparison (all time controls).** Validation = mean 3-fold grouped CV MAE on the tuning sample; test = the untouched 20% split, scored once.

| Model | Best hyperparameters | Validation MAE | Test MAE / RMSE / R² | Observations |
|---|---|---|---|---|
| Baseline (mean) | – | – | 525.8 / 613.2 / 0.000 | the floor |
| Linear regression | – | ≈ 335.4 (ridge with α → 0) | 336.4 / 416.6 / 0.538 | interpretable; misses non-linear effects |
| Ridge | α = 10 | 335.4 | 336.4 / 416.6 / 0.538 | identical to linear; little variance to shrink |
| Random forest (tuned) | depth 16, mcw 5, colsample 0.8, 300 trees | 307.2* | 296.5 / 373.2 / 0.630 | tuning gained 10 Elo; slowest to train (258 s on CPU) |
| **Gradient boosting (selected)** | 800 trees, lr 0.05, depth 8, mcw 20, subsample 0.8, colsample 0.8 | **284.5** | **277.6 / 352.8 / 0.669** | best on every metric; 10 s on GPU |

\*CV with 100 trees; the test model uses 300.

Validation MAEs are higher than test MAEs because CV models were trained on 80,000 rows (two folds of the 120,000-row sample) rather than 827,206; the ranking is the same in both.

**By speed** (models with the original hand-set hyperparameters; per-speed models were not re-tuned):

| Group | Baseline | Linear | Ridge | Random forest | Gradient boosting | GB R² |
|---|---|---|---|---|---|---|
| Bullet (60+0) | 571.2 | 336.1 | 336.1 | 313.8 | **296.0** | 0.675 |
| Blitz | 518.5 | 331.2 | 331.2 | 305.1 | **277.7** | 0.659 |
| Rapid (600+0) | 486.9 | 304.4 | 304.4 | 276.7 | **256.9** | 0.663 |

![Model comparison](figures/mle_model_comparison.png)

![Predicted vs actual](figures/mle_pred_vs_actual.png)

**Selected model: gradient boosting**, one per speed in the application. It has the lowest overall error in every group and trains in seconds on a GPU. Linear models are slightly better only in the 1400–1999 bands (e.g. 217 vs 248 at 1600–1799), because they pull every prediction hard toward the middle, which costs them heavily everywhere else. Gradient boosting is less interpretable than ridge, which we address with feature importance and per-prediction SHAP values (Section 13). Ridge equals plain linear regression because, with 800k rows and about 70 input columns, there is little variance for the penalty to remove. Slower games are easier to rate (rapid < blitz < bullet) because with more time the moves reflect skill more than speed and luck. The application uses per-speed models because lichess keeps a separate rating pool for each speed (Section 12 shows they are no more accurate than the shared model).

## 12. Error Analysis

![Error by rating band](figures/mle_error_by_band.png)

| True rating | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2200 | 2400 | 2600 | 2800 | 3000 | 3200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GB test MAE | 392 | 309 | 281 | 275 | 260 | 252 | 248 | 259 | 263 | 277 | 300 | 331 | 395 | 481 | 649 |

Error analysis uses the selected model's predictions on all 206,802 test rows. The model was retrained on CPU to obtain them: MAE 277.7, matching the GPU run's 277.6.

| Slice | Test MAE |
|---|---|
| Within 200 Elo of the true rating | 44% of rows |
| Within 400 Elo | 75% of rows |
| Off by more than 600 Elo | 9.0% of rows |
| Game length ≤ 20 / 21–30 / 31–40 / 41–60 / 60+ moves | 298 / 284 / 278 / 264 / 237 |
| Game reached move 31 (endgame ACPL available) vs not | 267 vs 288 |
| Result: loss / draw / win | 277 / 246 / 281 |
| Bullet / blitz / rapid rows (shared model) | 297 / 278 / 256 |

**Mean bias (predicted − true) by band:** +392 at 400–599, +136 at 1200, −25 at 1600, −155 at 2000, −318 at 2600, −478 at 3000. The slope of predicted on true rating is 0.67: every estimate is pulled about a third of the way toward the mean.

**What the largest errors look like.** The 18,553 rows off by more than 600 points are split almost evenly between over- and under-estimates (48% / 52%), and their average features are close to the overall average (opening ACPL 32 vs 36; game length 32 vs 34 moves). They are not a separate kind of game; they are players who had an unusually good or bad day. This is irreducible noise for a one-game model, and multi-game averaging is the fix. Longer games are rated better because they contain more evidence, and draws are rated best, likely because drawn games tend to be long and evenly played.

**Shared vs per-speed models.** The shared model scores 297 / 278 / 256 on bullet / blitz / rapid test rows, essentially the same as the dedicated models (296 / 278 / 257). Specialising adds no accuracy; we keep per-speed models only to match lichess's rating pools.

- **Regression toward the mean.** Errors are lowest (about 250) between 1400 and 2000 and rise sharply at the ends. One game rarely gives enough evidence for an extreme estimate, so predictions are pulled toward the middle; the predicted-vs-actual plot shows the flattened slope.
- **Sparse extremes.** Above 2800 there are few training games (Section 5), and above 3000 only 547 test rows.
- **Learning curve.** Error falls from 302 (10k rows) to 280 (300k) and only to 278 at 827k rows. More games of the same kind would barely help; the remaining error comes from how little one game reveals.

![Learning curve](figures/mle_learning_curve.png)

- **Engines are out of distribution.** In 72 games of our engine Turk against Stockfish, the model rated Turk 160–430 points below its rating from results (1380 vs 1540, 1460 vs 1830, 1618 vs 2050). Three causes: it was trained on human-vs-human games between similar ratings, so `opp_acpl` pulls both estimates together; an engine's openings and clock use are unlike any human's; and these games had no clock, so time features were imputed. In a human blitz game against Turk the human was rated 1755, a plausible value, while Turk was rated 1125.

## 13. Model Interpretation

![Feature importance](figures/mle_feature_importance.png)

| Rank | Feature | Share of gain |
|---|---|---|
| 1 | `acpl_opening` | 38.9% |
| 2 | `opp_acpl` | 11.5% |
| 3 | `time_control` | 7.3% |
| 4 | `acpl_middlegame` | 6.9% |
| 5 | `time_per_move` | 6.3% |
| 6 | `time_first10` | 5.6% |
| 7 | `time_per_move_std` | 5.0% |
| 8 | `capture_rate` | 4.8% |
| 9 | `eco_group` | 3.3% |

![Ridge coefficients](figures/mle_ridge_coefficients.png)

- **Opening play dominates.** Strong players know theory and lose almost nothing in the first ten moves; weaker players often lose material early.
- **Time is spent unevenly by strong players.** Ridge gives −219 Elo per SD of average time per move but +209 per SD of its spread: at the same average, strong players play routine moves fast and save time for critical moments.
- **Error counts add little once phase ACPLs are known** (ridge coefficients ≤ 12 Elo per SD).
- **Per-prediction explanations.** The application shows XGBoost SHAP contributions for each estimate, which sum exactly to the prediction, e.g. "opening ACPL +210, time per move −80".

## 14. Limitations

- One game is a small sample; the estimate carries an error of about 250 Elo in the middle of the range and more at the extremes.
- Only engine-analysed games (about 10% of lichess) were used, which may favour players who request analysis.
- Middle-rating buckets filled during the first days of July, so the sample is not uniform in time (unlikely to matter within one month).
- Engines and unusual time controls are outside the training distribution (Section 12).
- Hyperparameters were tuned on all time controls together, on a 60,000-game sample, with a modest random search (10 boosting configurations); per-speed models keep the hand-set values.
- Live use differs slightly from training: the result is unknown until the game ends (set to a draw until then) and the opening family is not looked up.

## 15. Conclusion and Future Work

A gradient-boosting model rates a player from one game with about 280 Elo average error, roughly half the baseline's, explaining about two-thirds of the rating variance, and it reads like chess knowledge: opening accuracy, the opponent's play and time management drive it. The flat learning curve shows that the limit is information per game, not data volume. **Future work:** combine estimates over several games per player; retrain without the opponent features (or with engine games) to rate engines fairly; add opening-book features; and calibrate prediction intervals so the application can show "1650 ± 230".

## 16. Demonstration

`python website.py` → `http://localhost:8000`. On the **Elo predictor** page any game (lichess or chess.com PGN, a move list, or a FEN plus moves) is analysed by Stockfish and both players are rated, with an estimate graph across the game and SHAP reasons. During a game against Turk or a friend the estimate updates after every move. On a real 5+0 dataset game replayed through the live pipeline, our own Stockfish evaluations gave ACPL 42 vs lichess's 43 and estimates within about 25 Elo of those from lichess's evaluations, confirming that live inputs match the training data.

[Insert screenshot: Elo predictor page with a pasted game, estimate graph and SHAP reasons]

## References

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Fiekas, N. (2024). *python-chess: A chess library for Python* (Version 1.11.2) [Computer software]. https://github.com/niklasf/python-chess

Lichess.org. (2026). *Lichess open database: Standard rated games, July 2026* [Data set]. https://database.lichess.org/

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

The Stockfish developers. (2025). *Stockfish* (Version 18) [Computer software]. https://stockfishchess.org/
