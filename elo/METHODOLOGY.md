# Elo Prediction from a Single Game: Methodology

This document explains, step by step, what the Elo predictor does and why each choice was made. It is written so the team can present it to the evaluators.

**The task:** given one rated game of chess, predict the rating (Elo) of each player from *how they played*. It is a **regression** problem: the target is a number (the player's lichess rating), not a class.

Pipeline overview:

```
lichess_db_standard_rated_2026-07.pgn.zst   (29 GB, 89.3M games)
        │  elo/prepare_data.py   – filter + rating-balanced sampling
        ▼
data/games_subset.csv.gz                    (517,004 games)
        │  elo/features.py       – one row per player per game
        ▼
data/features.csv.gz                        (1,034,008 rows)
        │  elo/train.py          – train + evaluate regression models
        ▼
models/*.joblib, results/*.csv
        │  elo/analysis.py       – feature importance, coefficients, learning curve
        │  elo/live_board.py     – pygame board: 2-player, vs Turk, or review a pasted game
```

All scripts run on your own machine with the project's `.venv`:

```
.venv\Scripts\python.exe elo\prepare_data.py
.venv\Scripts\python.exe elo\features.py
.venv\Scripts\python.exe elo\train.py
.venv\Scripts\python.exe elo\analysis.py
.venv\Scripts\python.exe main.py
```

The last one is the app itself (`main.py`, at the project root, is the one command to actually run and use the project — it just hands off to `elo\live_board.py`). Running `elo\live_board.py` directly still works too, if you're in the `elo/` folder.

Each script also accepts an optional number to run on a small sample for testing. For example, `train.py 50000` trains on the first 50,000 rows only.

---

## 1. The dataset

**Source:** the Lichess Open Database (https://database.lichess.org/), file `lichess_db_standard_rated_2026-07.pgn.zst`. It holds every rated standard-chess game played on lichess.org in July 2026, about **89.3 million games**, stored as zstandard-compressed PGN.

**Why lichess and not chess.com?** We looked for chess.com data first. Chess.com has no bulk download. Its public API only returns games one player and one month at a time, and parallel requests get rate-limited. Building a large, unbiased dataset that way is impractical, and any sample would be skewed toward whichever players we started from. The public chess.com datasets on Kaggle hold only 2k–60k games. The lichess dump is complete, official and free.

**What one game contains** (see `dataset_head.txt` and `recon_output/`):

| Field | Example | Use |
|---|---|---|
| `Event` | Rated Blitz game | speed category |
| `Site` | https://lichess.org/ZoaIX0pA | unique game id |
| `WhiteElo`, `BlackElo` | 1533, 1545 | **target** (the ratings we predict) |
| `WhiteRatingDiff`, `BlackRatingDiff` | -6, +5 | used only as a data-quality filter |
| `Result` | 0-1 | feature (player's score) |
| `TimeControl` | 300+0 | feature (300 s base, 0 s increment per move) |
| `Termination` | Normal / Time forfeit | filter + feature |
| `ECO`, `Opening` | C41, Philidor Defense | feature (opening family) |
| movetext | `1. e4 { [%eval 0.18] [%clk 0:05:00] } ...` | moves, engine evaluations, clock times |

The `recon_output/` folder was produced by `dataset_stats.py`, which counted every header value across the whole file. Key facts from it:
- 100% of games have both ratings, the time control and the opening. 99% have rating changes.
- Results: 49.4% White wins, 46.2% Black wins, 3.8% draws, 0.5% unfinished (`*`).
- Terminations: 67.4% normal, 31.8% on time, 0.75% abandoned.
- Player ratings: median ≈ 1658, middle 80% between 1114 and 2147.

**Engine evaluations.** About **10% of games** have been analysed by lichess's Stockfish, at a player's request. Those games carry an `[%eval x]` tag after every move: the engine's score for the position in pawns from White's point of view, or `#n` for a forced mate in *n*. The moves also carry lichess's annotation marks: `?!` inaccuracy, `?` mistake, `??` blunder. We measured this on the first 200,000 games: 10.4% had evals. These evals let us measure **move quality** without running a chess engine ourselves.

---

## 2. Step 1: Building the training subset (`prepare_data.py`)

We do not train on all 89M games. They don't fit in memory, and most of them would add nothing. The script reads the compressed file once as a stream, a line at a time, and keeps a game only if it passes every filter below.

### 2.1 Filters

| Filter | Rule | Why |
|---|---|---|
| Time control | one of `60+0, 180+0, 300+0, 600+0, 180+2` | These are the 5 most played time controls, covering 79.5% of all games (23.6M, 16.8M, 11.5M, 11.2M and 7.9M games). Rare time controls add noise and too few examples to learn from. |
| Termination | `Normal` or `Time forfeit` | Abandoned, unterminated and rules-infraction games don't show real play. |
| Result | `1-0`, `0-1` or `1/2-1/2` | Drops unfinished games (`*`). |
| Rating change present | game has `WhiteRatingDiff` | Removes the ~1% of games where the rating change is missing. |
| Engine evals present | movetext contains `%eval` | Move-quality features need evals. |
| Length | at least 20 half-moves (plies) | A 6-move game says almost nothing about skill. |

### 2.2 Rating-balanced sampling

Lichess ratings are bell-shaped: far more 1500s than 2600s or 700s. Trained on that natural distribution, a model learns that guessing ≈1650 is usually close and rarely predicts extreme ratings. To avoid this, the subset is **balanced**:

- Each game goes into a **bucket** by (time control, rating band). The rating band is the game's *average* rating (White + Black) / 2, rounded down to 100 (600–699, 700–799, …). Everything below 600 joins the 600 band, and everything at 2800 or above joins the 2800 band. We use the average because lichess pairs players of similar strength, so both players usually fall in the same band.
- Each bucket holds at most **5,000 games**. Once a bucket is full, later games for it are skipped.
- That gives 5 time controls × 23 bands = 115 buckets, for at most 575,000 games.

### 2.3 Result

Full scan in 15 minutes. **517,004 games** were kept. 99 of the 115 buckets are full. Some buckets at the extremes have fewer than 5,000 games: very high ratings in slow time controls (only 35 games at 2800+ in 600+0), and the lowest band in some controls. Very few such games exist with engine analysis. The full table is in `data/subset_bucket_counts.csv`.

**Known limitation:** buckets in the middle of the rating range filled up within the first days of July, so those buckets mostly hold early-July games. This is unlikely to matter, since playing style doesn't change within a month.

---

## 3. Step 2: Features (`features.py`)

Every game becomes **two rows**, one for White and one for Black. Each row describes how *that player* played. The target is that player's rating. 517,004 games give **1,034,008 rows**.

### 3.1 Why the opponent's rating is not a feature

Lichess matchmaking pairs players of similar rating, so the opponent's rating is almost the answer. A model given it would just copy it and learn nothing about chess skill. It would also be useless in our final product, where a person plays our engine, which has no lichess rating. So the opponent's rating is **excluded**, and so are both `RatingDiff` fields, which depend on the ratings.

We **do** include how well the opponent played (their accuracy, centipawn loss, blunders). That is visible in the moves themselves and gives context: a 70% accuracy means something different against a strong opponent than against a weak one.

### 3.2 Parsing the movetext

Every move looks like `12. Nf3?! { [%eval -0.34] [%clk 0:04:58] }`. We use regular expressions to extract, for each half-move:
- the move in SAN, with any annotation mark (`?!`, `?`, `??`)
- the evaluation, converted to centipawns (1 pawn = 100 cp) from White's point of view and capped at ±1000 cp. A forced mate counts as ±1000.
- the clock after the move, in seconds

White makes the even-numbered half-moves (0, 2, 4, …) and Black the odd ones.

### 3.3 Move-quality features

**Centipawn loss (CPL)** of a move = how much the evaluation got worse *for the player who moved*:

```
eval_before = evaluation before the move   (mover's point of view)
eval_after  = evaluation after the move    (mover's point of view)
loss        = max(0, eval_before − eval_after)
```

For Black, both evals are multiplied by −1 to switch to Black's point of view. The position before the first move counts as +20 cp, the usual engine score of the start position. A perfect move loses 0. A blunder that drops a piece loses 300+.

**Accuracy** uses lichess's published formulas. It first converts centipawns to a win chance:

```
win% (cp)  = 50 + 50 · ( 2 / (1 + e^(−0.00368208 · cp)) − 1 )
accuracy   = 103.1668 · e^(−0.04354 · (win%_before − win%_after)) − 3.1669     (clipped to 0–100)
```

Accuracy is gentler than CPL in positions that are already won or lost. Losing 300 cp when you are 15 pawns up changes nothing, and accuracy reflects that.

| Feature | Definition |
|---|---|
| `acpl` | average centipawn loss over the player's moves |
| `median_cpl` | median centipawn loss (less sensitive to one huge blunder) |
| `accuracy` | average lichess accuracy (0–100) |
| `near_best_rate` | share of moves losing < 10 cp (essentially the engine's choice) |
| `acpl_opening` | ACPL over the player's moves 1–10 |
| `acpl_middlegame` | ACPL over moves 11–30 |
| `acpl_endgame` | ACPL over moves 31+ (missing if the game ended earlier) |
| `inaccuracy_rate`, `mistake_rate`, `blunder_rate` | share of moves lichess marked `?!`, `?`, `??` |

We also tried a "loss ≥ 300 cp" rate. It matched `blunder_rate` in 91% of rows, so we dropped it as redundant.

### 3.4 Style features

| Feature | Definition |
|---|---|
| `moves` | number of moves this player made |
| `plies` | total half-moves in the game |
| `capture_rate` | share of the player's moves that are captures (`x`) |
| `check_rate` | share of the player's moves that give check (`+` or `#`) |
| `castled_move` | the move number on which the player castled (0 = never) |

### 3.5 Clock (time-management) features

Time spent on a move = previous clock − current clock + increment. Different time controls give very different amounts of time, so every time feature is a **fraction**, which makes 1-minute and 10-minute games comparable. `total_time` = base time + increment × number of the player's moves.

| Feature | Definition |
|---|---|
| `time_per_move` | average time spent per move ÷ total_time |
| `time_per_move_std` | standard deviation of time per move ÷ total_time (steady vs. erratic thinking) |
| `time_first10` | average time per move over the first 10 moves ÷ total_time (strong players play openings fast) |
| `time_trouble_rate` | share of moves played with < 10% of the base time left |
| `clock_left_end` | clock remaining after the player's last move ÷ base time |

### 3.6 Game-context features

| Feature | Definition |
|---|---|
| `time_control`, `base_time`, `increment` | the time control |
| `is_white` | 1 if the player had White |
| `score` | 1 win, 0.5 draw, 0 loss |
| `lost_on_time`, `won_on_time` | whether the game ended on the clock, and for whom |
| `eco` | opening code. Training uses its first two characters (e.g. `B9`), 50 opening families. |
| `opp_acpl`, `opp_accuracy`, `opp_blunder_rate`, `opp_mistake_rate` | the opponent's move quality (see 3.1) |

Features that can't be computed (for example `acpl_endgame` in a 25-move game) are left empty (NaN). They are filled in during training (see 4.3).

---

## 4. Step 3: Training and evaluation (`train.py`)

### 4.1 Train/test split

The data is split **80% training / 20% testing by game** (`GroupShuffleSplit`, with game id as the group). Both rows of a game always land on the same side. With a plain row-wise split, the White row of a game could be in training and the Black row in testing. They share the same game length, result and opponent statistics, so test scores would come out higher than they should. The random seed is fixed at 42, so results are reproducible.

### 4.2 Two set-ups

Lichess keeps a **separate rating per speed**. The same person might be 1800 in blitz and 1600 in bullet. So we train:
1. **one model on all 5 time controls together**, with the time control as a feature
2. **one model per speed**: bullet (60+0), blitz (180+0, 180+2, 300+0), rapid (600+0). These follow lichess's own speed categories.

Comparing the two shows whether specialised models beat a single shared one.

### 4.3 Preprocessing

- **Missing values:** replaced by the median of that feature in the training set (`SimpleImputer`).
- **Scaling** (linear models only): each feature is standardised to mean 0 and standard deviation 1 (`StandardScaler`). Linear models need this so the regularisation treats every feature fairly. Tree models don't care about scale.
- **Categories** (time control, opening family): one-hot encoded. Opening families seen fewer than 20 times are merged into one group.

All of this lives inside a scikit-learn `Pipeline`, so it is learned from the training data only and applied unchanged to the test data. Nothing leaks from the test set.

### 4.3b Removing duplicate features

The first version trained on all 30 numeric features. The linear model's coefficients were then unreadable. For example, `moves` got −266 and `plies` +266 (`plies` = 2 × `moves`, so the two cancel), and `accuracy` got a *negative* weight. We measured the correlation between every pair of features on 200,000 rows and removed one feature from each duplicate pair:

| Removed | Why | Kept instead |
|---|---|---|
| `plies` | = 2 × `moves` (r = 1.00) | `moves` |
| `acpl` | the average of the three phase ACPLs | `acpl_opening`, `acpl_middlegame`, `acpl_endgame` |
| `accuracy` | computed from the same centipawn losses (r = 0.88 with `acpl`) | the phase ACPLs |
| `median_cpl` | r = 0.74 with `near_best_rate` | `near_best_rate` |
| `opp_accuracy`, `opp_blunder_rate`, `opp_mistake_rate` | all duplicate the opponent's ACPL (r up to 0.88) | `opp_acpl` |
| `base_time`, `increment` | fully determined by the `time_control` category | `time_control` |

That leaves **21 numeric features** plus the 2 categorical ones. `features.py` still computes everything, because the live board shows accuracy and overall ACPL. `train.py` simply doesn't feed the removed columns to the models (the list is at the top of the file, with the reasons).

**Effect, checked on the same 200,000-row sample:** gradient boosting MAE 247.2 → 248.9 (+1.7 Elo) and ridge 267.4 → 269.1. The cost is negligible. Every ridge coefficient now reads sensibly on its own: higher opening ACPL → lower rating, more near-perfect moves → higher rating, and so on.

*Full-data results of both versions are in 4.7 (run 1 = 30 features, run 2 = 21 features).*

### 4.4 Models (simplest to most powerful)

| Model | What it does | Why it's included |
|---|---|---|
| **Baseline (mean)** | always predicts the average training rating | The floor. Any useful model must beat it. |
| **Linear regression** | rating = w₀ + w₁·x₁ + … + wₙ·xₙ, fitted by least squares | The simplest real regression model. Its weights are easy to interpret. |
| **Ridge regression** | linear regression plus a penalty α·Σw² (α = 10) that shrinks the weights | Handles correlated features (e.g. `acpl` and `accuracy`) more stably. |
| **Random forest** | average of 300 independent decision trees, each grown on a random 80% of the rows, considering a random 50% of the features at each split (max depth 12, min child weight 20) | Captures non-linear effects and feature interactions. Averaging many different trees reduces variance. |
| **Gradient boosting** | builds 800 trees one after another, each fitted to the errors the previous trees still make (learning rate 0.05, max depth 8, min child weight 20, 80% row and column sampling, L2 penalty 1.0) | Usually the strongest model on tabular data. |

The libraries implement the models. The data pipeline, features, evaluation and comparison are our own code. Linear models, preprocessing and metrics come from **scikit-learn**. The random forest and gradient boosting come from **XGBoost** and train on the laptop's **NVIDIA GPU** (RTX 5070 Ti, `device="cuda"`). scikit-learn only runs on the CPU, where the tree models on a million rows were slow. In XGBoost, a random forest is one boosting round that grows 300 trees in parallel and averages them (`n_estimators=1, num_parallel_tree=300, learning_rate=1`). Set `DEVICE = "cpu"` in `train.py` to run on a machine without an NVIDIA GPU.

### 4.5 Metrics

| Metric | Meaning |
|---|---|
| **MAE** (mean absolute error) | average size of the error in rating points, e.g. "off by 200 Elo on average". The headline number. |
| **RMSE** (root mean squared error) | like MAE, but punishes large errors more |
| **R²** | share of the rating variation the model explains: 0 = no better than the baseline, 1 = perfect |

`results/error_by_rating_band.csv` also breaks MAE down by 200-point bands, which shows where the model is weak (usually the extremes).

### 4.6 Outputs

- `results/model_scores.csv`: MAE / RMSE / R² for every (group, model) pair
- `results/error_by_rating_band.csv`: MAE per 200-Elo band for every (group, model) pair
- `models/elo_<group>_gradient_boosting.joblib`: the trained gradient-boosting models, which the pygame app will load later

### 4.7 Results

Current model (run 2, 21 numeric features after removing duplicates; see 4.3b). 827,206 training rows and 206,802 test rows. Linear models trained on the CPU, the tree models on the GPU.

| Group | Baseline MAE | Linear MAE | Ridge MAE | Random forest MAE | **Gradient boosting MAE** | Gradient boosting R² |
|---|---|---|---|---|---|---|
| All time controls | 525.8 | 336.4 | 336.4 | 306.1 | **277.6** | 0.669 |
| Bullet (60+0) | 571.2 | 336.1 | 336.1 | 313.8 | **296.0** | 0.675 |
| Blitz (180+0, 180+2, 300+0) | 518.5 | 331.2 | 331.2 | 305.1 | **277.7** | 0.659 |
| Rapid (600+0) | 486.9 | 304.4 | 304.4 | 276.7 | **256.9** | 0.663 |

**Run history** (kept for the report; all numbers in `results/history/`):

| Run | Numeric features | Gradient boosting MAE (all) | R² | Ridge MAE (all) | Why |
|---|---|---|---|---|---|
| 1 | 30 | 273.2 | 0.679 | 331.3 | first full run |
| 2 | 21 | 277.6 | 0.669 | 336.4 | removed duplicate features so the model can be explained |

Run 2 is **4 Elo less accurate** and gives up 0.01 of R². In return, every linear coefficient can be read on its own and the feature importances aren't split across copies of the same feature. Since our goal is a model we can understand and explain, we keep run 2.

**What this shows:**
- **Every model beats the baseline by a wide margin.** Gradient boosting cuts the average error roughly in half (526 → 278 Elo) and explains about 67% of the rating variation (R² ≈ 0.67).
- **Model ranking:** gradient boosting > random forest > linear = ridge, in every group. The tree models win because the relationship is non-linear. For example, centipawn loss matters much more between 800 and 1600 than between 2200 and 2600, and features interact, such as time use with move quality. Ridge equals plain linear regression because with ~800k rows and ~70 input columns there is almost no overfitting for the penalty to fix.
- **Slower games are easier to predict** (rapid 257 < blitz 278 < bullet 296). With more time, the moves reflect skill more than speed and luck.
- **The baseline's error is large because the data is rating-balanced.** Ratings spread from 400 to 3400 (standard deviation ≈ 614), so guessing the mean is badly wrong at both ends. MAE values from unbalanced data, where most players sit near 1600, are not comparable to these, which is why R² is the fairer comparison.

**Error by rating band** (gradient boosting, all time controls, `results/error_by_rating_band.csv`):

| Rating | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2200 | 2400 | 2600 | 2800 | 3000 | 3200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE run 2 | 392 | 309 | 281 | 275 | 260 | 252 | 248 | 259 | 263 | 277 | 300 | 331 | 395 | 481 | 649 |
| MAE run 1 | 369 | 296 | 275 | 273 | 258 | 250 | 246 | 258 | 260 | 273 | 295 | 323 | 389 | 474 | 642 |

The model is most accurate in the middle (≈250 Elo error around 1400–2000) and worst at the extremes. This is **regression toward the mean**: one game rarely gives enough evidence to predict a very high or very low rating with confidence, so predictions get pulled toward the middle. Ratings above 2800 also have very few training games (see 2.3).

---

## 5. Step 4: Understanding the model (`analysis.py`)

Accuracy alone doesn't explain *why* the model predicts what it does. This script produces three tables in `results/`:

1. **Feature importance** (`feature_importance.csv`). For the gradient-boosting model trained on all time controls, XGBoost records how much each feature reduced the prediction error, summed over every tree split that used it ("total gain"). We convert these to percentages. The one-hot opening and time-control columns are added back together, so each original feature gets one number. A high percentage means the model leans on that feature heavily.
2. **Ridge coefficients** (`ridge_coefficients.csv`). The features are standardised, so each coefficient reads as *"how many Elo points the prediction changes when this feature rises by one standard deviation, with the others held fixed."* Negative means the feature goes with lower ratings (e.g. ACPL). **Caution:** features that measure nearly the same thing (`acpl`, `accuracy`, `near_best_rate`) share the effect between them, and one can even take a surprising sign. That is multicollinearity, a known limit of reading linear coefficients. Read them as a group.
3. **Learning curve** (`learning_curve.csv`). Gradient boosting is retrained on 10k, 30k, 100k, 300k and all ~827k training rows (whole games each time) and scored on the same test set. If the error keeps falling, more data would help. If it flattens, it wouldn't, and the limit is how much one game reveals.

**Results (run 2, current model):**

*Feature importance (top 9 of 23):*

| Feature | Importance |
|---|---|
| `acpl_opening` (centipawn loss in the first 10 moves) | 38.9% |
| `opp_acpl` (opponent's centipawn loss) | 11.5% |
| `time_control` | 7.3% |
| `acpl_middlegame` | 6.9% |
| `time_per_move` | 6.3% |
| `time_first10` | 5.6% |
| `time_per_move_std` | 5.0% |
| `capture_rate` | 4.8% |
| `eco_group` (opening family) | 3.3% |

By far the strongest signal is **how accurately a player handles the opening**. That makes sense: stronger players know opening theory and rarely lose anything in the first 10 moves, while weaker players often do. The **opponent's** play comes second. Players are matched by rating, so a sloppy opponent suggests a lower-rated game. **Time-management** features (time per move, its spread, speed in the opening) together carry about 17%. Compared with run 1, the removed duplicates' importance moved onto the features that remain. For example, `base_time` (6.2%) became `time_control` (7.3%), and the opponent's accuracy/blunder features merged into `opp_acpl` (8.0% → 11.5%).

*Ridge coefficients (Elo per +1 standard deviation, largest first):* `time_per_move` −219, `time_per_move_std` +209, `acpl_opening` −152, `time_first10` −96, `capture_rate` −78, `clock_left_end` −70, `acpl_middlegame` −64, `near_best_rate` +63, `opp_acpl` −54.
- **Move quality reads as expected:** losing more in the opening/middlegame → lower rating, more near-perfect moves → higher rating.
- **Time:** spending more time per move on average goes with *lower* ratings, but spending it *unevenly* goes with *higher* ratings. These two features are moderately correlated (r = 0.70), so read them together. Given the same average, strong players play routine moves fast and save their time for critical moments. Weaker players spend time more evenly.
- **Small coefficients** for blunder/mistake/inaccuracy rates (≤ 12) mean that once the phase ACPLs are known, counting the errors adds little new information.
- In run 1, before removing duplicates, these numbers were unreadable: `moves` −266 vs `plies` +266, and `accuracy` came out negative. That is **multicollinearity**, and it's why we removed the duplicates.

*Learning curve:*

| Training rows | MAE run 2 | R² run 2 | MAE run 1 | R² run 1 |
|---|---|---|---|---|
| 10,000 | 301.9 | 0.612 | 298.1 | 0.622 |
| 30,000 | 291.9 | 0.636 | 287.6 | 0.646 |
| 100,000 | 284.0 | 0.654 | 279.9 | 0.664 |
| 300,000 | 279.7 | 0.664 | 275.3 | 0.674 |
| 827,206 (all) | 277.6 | 0.669 | 273.2 | 0.679 |

In both runs the curve has **flattened**: going from 300k to 827k rows gained only about 2 Elo. More games of the same kind would barely help. The remaining error comes from how little a single game reveals about a player, not from too little data.

---

## 6. Step 5: Live Elo board (`live_board.py`)

A pygame window where **two people play each other** on one computer and the model estimates both players' ratings **after every move**. A third mode, **"Play vs Turk"**, replaces the second human with the Turk engine (FAI project) — see `elo/vs_turk.py` and `engine/METHODOLOGY.md` §10.

**How one move becomes a rating estimate:**
1. The move is made on the board (`python-chess` checks it is legal). The player's clock after the move is recorded, like lichess's `[%clk]`.
2. **Stockfish 18** evaluates the new position at depth 16 in a **background thread**, so the board never freezes. This is the same kind of evaluation as lichess's `[%eval]` tags, capped at ±1000 cp with mates mapped to ±1000.
3. The move gets lichess's annotation from the drop in the mover's win chance: **≥ 15 points = blunder (`??`), ≥ 10 = mistake (`?`), ≥ 5 = inaccuracy (`?!`)**. These are lichess's thresholds (`features.annotation_glyph`). On 2,000 dataset games our rule agreed with lichess's own marks on 92% of moves. Most disagreements are between neighbouring grades, e.g. `?` vs `?!`.
4. `features.player_rows()` turns the game so far into **exactly the same features** as the training data. The dataset and the live board share this function, so training and play cannot drift apart. The `features.py` code was reorganised into this shared function, and we confirmed that its output on the dataset is unchanged.
5. The gradient-boosting model for the chosen speed (bullet, blitz or rapid) predicts both ratings. The panel shows each player's estimate, accuracy, ACPL, blunder/mistake counts, and a graph of both estimates over the game.

**Check that the live pipeline matches the training data:** we replayed a real 300+0 game from the dataset through the live board with its real clock times. Our own Stockfish evals gave **ACPL 42 vs. 43** from lichess's evals for White, and rating estimates within **~25 Elo** of the estimates from lichess's evals. Stockfish took ~0.15 s per position.

**Differences from training games, and how they are handled:**
- **While the game is running**, the result isn't known yet, so `score` is set to 0.5 (a draw) and `lost_on_time`/`won_on_time` to 0. When the game ends (checkmate, stalemate, draw rules, flag fall or resignation) the real result is filled in and the estimate updates.
- **Early in the game**, the model was trained only on games of 20+ half-moves, so estimates before that are labelled "early estimate".
- **Opening (ECO) code:** the board doesn't look up the opening name, so the opening family is unknown (`?`) and that feature contributes nothing. It carries ~3% of the importance, so the effect is small.
- **Promotion** always makes a queen (simplification).
- **Clocks** start after both players' first moves, as on lichess. The increment is added after each move.

**Controls:** pick a time control on the start screen, click a piece then its target square. E (or the button) = show/hide the Elo estimates, R = resign (side to move), N = new game, Esc = quit.

**Show/hide toggle:** seeing the estimate during a game can influence how people play, and early estimates are unreliable (see above). With the estimates hidden, the panel shows only the clocks. Estimated Elo, accuracy, blunder counts and the graph all stay hidden until the game ends, and then they are revealed automatically.

**Piece images:** the team supplies the artwork. Put 12 PNG files in `assets/pieces/` named `wK wQ wR wB wN wP bK bQ bR bB bN bP` (`.png`). Until then, pieces are drawn as outlined letters.

**Libraries:** `pygame-ce` (the community edition of pygame, with the same `import pygame` API; the original `pygame` package has no build for Python 3.14), `python-chess` for rules and talking to Stockfish, and Stockfish 18 from `Documents\stockfish\` (path set by `STOCKFISH_PATH` at the top of the script).

### 6.1 Reviewing a pasted game (`review.py`)

The start screen has a **"Review a pasted game"** button. Copy a game, press **Ctrl+V** (or drag a `.pgn`/`.txt` file onto the window), and the board rates both players.

**Accepted formats:**

| Input | Example | What is used |
|---|---|---|
| PGN (lichess, chess.com, any site) | full export with headers | moves, clocks `[%clk]`, TimeControl, Result, Termination, ECO, player names and real ratings (shown next to the estimate for comparison), FEN/SetUp |
| SAN move list | `1. e4 e5 2. Nf3 Nc6` or `e4 e5 Nf3` | moves only |
| UCI move list | `e2e4 e7e5 g1f3` | moves only |
| FEN + moves | FEN on line 1, moves below | start position + moves |
| FEN alone | `rnbqkbnr/... b KQkq - 0 1` | **rejected**: one position has no moves to judge, and the screen says so |

**What happens:**
1. **Parse** with python-chess. Illegal moves or unreadable text give a clear message on screen.
2. **Analyse:** Stockfish evaluates the start position and the position after every move, with a progress bar.
3. **Annotate** each move with lichess's thresholds (as in the live board).
4. **Predict** with the same `features.player_rows()` and per-speed model. Estimates are computed after every move for the graph, and the final estimate uses the real result.
5. **Step through** the game with Left/Right (Home/End to jump). A marker on the graph shows the current move.

**When information is missing**, the screen lists what was assumed:
- **No TimeControl header:** taken from the first clock time if there are clocks, otherwise treated as 5+0 blitz.
- **No clock times:** time features are left empty, and the model fills them with typical (median) values, so the estimate relies on move quality alone.
- **No result** (unfinished game): counted as a draw.
- **chess.com specifics:** its `TimeControl "180"` means 180+0, and termination text such as "won on time" is recognised as a time forfeit.
- **Other time controls** (e.g. 15+10) use lichess's speed rule (estimated duration = base + 40 × increment: < 3 min bullet, < 8 min blitz, otherwise rapid) to pick the model.

**Games that start from a FEN with Black to move:** `features.side_features` takes a `first_side` argument, so Black's moves are counted correctly, and a `start_eval`, the Stockfish eval of the starting position instead of the usual +0.20. The training data always starts from the normal position, so both have their old default values there. We confirmed the dataset features are unchanged.

---

## 7. Why predicting rating from one game is hard

A single game is a small, noisy sample. A 1500 player can play a brilliant 25-move game, and a 2200 player can blunder in time trouble. Published work on single-game rating prediction usually reports average errors of a couple of hundred Elo. Errors shrink when predictions from several games by the same player are combined, and the final app can do that by averaging the estimates over several games played against our engine.

## 8. Planned changes (to do later)

- **Sound effects.** The board is silent now. Add sounds for a move, a capture, check, castling, promotion, game start/end and low time, with a feel similar to chess.com's. We must **not** copy chess.com's actual sound files, which are its intellectual property (its API terms mention sound effects explicitly). The team will supply its own or freely licensed sounds (e.g. CC0), loaded with `pygame.mixer` from an `assets/sounds/` folder.
- **Better-looking UI, with our own design.** The current layout and colours look a lot like lichess. We don't want to copy any site's UI. We'll design our own look: colour palette, fonts, panel layout, move list, clocks, and an estimate graph with axes. The team supplies any images or fonts it needs. The move-quality stats (accuracy, ACPL, inaccuracies, mistakes, blunders) need a clearer, nicer presentation, with chess.com's game review as the inspiration but our own design.
- **Live evaluation bars (two).** A vertical bar beside the board showing who is better. It moves smoothly as the engine searches deeper and its evaluation settles, using python-chess's streaming analysis (`engine.analysis()`), which reports a new eval at every depth. Planned: **two bars side by side**. (1) A *deepening* bar: Stockfish's evaluation of the current position, updating live as it searches more moves ahead, so the bar drifts and settles. (2) A *fixed-depth* bar: the single evaluation per move that the Elo model actually uses for ACPL and accuracy (depth 16, taken once after the move). Comparing them shows how an evaluation changes with search depth, and that ACPL compares one fixed-depth number before and after each move. Later, a bar for our own Turk engine (FAI) can be added for comparison.
- **Pasted-game review navigation.** Today you can only step with the Left/Right keys. Planned, working like chess.com's game review, in our own visual style: a clickable move list on the right that jumps to that position, clicking a point on the estimate/eval graph to jump there, and making your own side lines (variations) from any position.
- **Game review section (with the FAI engine).** A full move-by-move breakdown of a finished game: each move's grade, the better move, the eval graph and both players' estimated ratings. It builds on the paste-a-game screen.

---

## 9. Link to the FAI project (Turk) — built

The final product combines both courses. A person plays the Turk engine (FAI project: minimax, alpha-beta, move ordering, quiescence search, iterative deepening and a transposition table, all built from scratch — see `engine/METHODOLOGY.md`) on the pygame board via the **"Play vs Turk"** mode (`elo/vs_turk.py`). Turk's moves are pushed through the exact same code path a human's mouse click would use, so the moves are analysed and the trained regression model estimates the rating exactly as it would for a second human — Stockfish keeps doing the evaluation that feeds the model, never Turk's own evaluation, so ACPL means the same thing it always has. The features above need only the moves, an evaluation per position and the clock times, so the app computes them the same way regardless of who (or what) is playing.

---

## 10. The website (`elo/predictor.py`, `elo/game_text.py`, `server/app.py`)

The pygame board's features moved to a local website (see `WEBSITE_PLAN.md`). The model and features are unchanged; only where the code lives moved:

- **`predictor.py`** holds `EloModel` and `speed_of`, which used to sit in `live_board.py`. The website's Python server and the pygame board both import them, and nothing in it imports pygame.
- **`game_text.py`** holds the pasted-game reader that used to be in `review.py` (same formats, same assumptions as 6.1).
- **Explanations ("Why these numbers?").** `EloModel.explain()` asks XGBoost for each prediction's **SHAP contributions** (`pred_contribs=True`): one number per input, in Elo points, that together with the model's average add up *exactly* to the prediction. One-hot columns are added back into their original feature (all `eco_group_*` columns become "opening family"). Feature importance (section 5) says what the model relies on *in general*; SHAP says what moved *this* player's estimate, e.g. "opening ACPL +210, time per move −80".
- **Evaluations.** On the website, Stockfish runs in the browser (Stockfish 19, WebAssembly) at the same depth 16 as the pygame board. Pasted games without `[%eval]` tags are analysed by the server's native Stockfish, as in `review.py`. Lichess PGNs that already carry `[%eval]` tags use those directly, exactly like the training data.
- **Clocks** follow lichess: they start after both players' first moves, and those first moves get no increment. Saved games store whole-second `[%clk]` values plus `[%eval]`, so any game played on the site can be re-rated later with the same inputs.
- **Every finished game is saved** (`saved_games/`, one JSON file each, including a PGN). When an estimate looks odd, the exact game can be replayed and explained.

**Known limitation, seen in practice:** one blitz game the engine won rated the human ~1755 and Turk ~1125. The side handling is correct. The model was trained on human games between players of similar rating, so `opp_acpl` (11.5% of importance) partly rates you by how well your opponent played. Against an engine that link doesn't hold. Turk's clock use and opening play are also unlike any human's. These are the most likely causes; neutralising the opponent features, or training a variant without them, would measure how much each one matters.

**Game review (website).** The review page labels every move from the drop in the mover's winning chances, using the same win% formula and the same ?! / ? / ?? thresholds (5 / 10 / 15 points) as `features.annotation_glyph`, so the review and the Elo model agree on what counts as a mistake. It adds finer grades below the inaccuracy line (Best = Stockfish's own move, Excellent < 2 points, Good < 5) and Forced for the only legal move. Accuracy and ACPL per player use the same per-move formulas as `side_features`. The review analyses at depth 18 (live play uses 16), so its Elo estimate can differ slightly from the one shown during the game.



---

## 11. Additions for the final report (`submission/`)

The final MLE report, slides and viva notes are in `submission/` (`MLE_Final_Report.docx/.pdf`, `MLE_Presentation.pptx`, `MLE_Presentation_and_Viva.md`). The charts are in `submission/figures/mle_*.png` (rebuilt by `submission/code/figs.py`). Three things were added on top of sections 1–10, because the course brief requires them.

### 11.1 Data quality and EDA facts (from `data/features.csv.gz`, all 1,034,008 rows)

| Check | Finding | What we did |
|---|---|---|
| Missing values | `acpl_endgame` missing in 510,757 rows (49.4%) because the game ended before move 31; `acpl_middlegame` in 3,324 (0.3%). Nothing else is missing | median imputation inside the pipeline (4.3) |
| Duplicates | 0 duplicate rows, 0 duplicate (game, colour) pairs | none needed |
| Outliers | heavy right tails: 6.2% of `acpl_opening` and 4.5% of `acpl_middlegame` values are IQR outliers. `acpl_middlegame` reaches 2,000 (a +1000 → −1000 swing), and `clock_left_end` reaches 50× the base time in a few rows (long increments) | kept: they are real blunders and real games, and tree models are robust to them |
| Provisional ratings | 420,167 games in the dump have White at exactly 1500, lichess's starting rating | balanced sampling caps each band at 5,000 games |
| Bucket fill | all but 14 of the 115 buckets reached 5,000 games; the short ones are at the extremes (e.g. 24 games at 2800+ in 300+0) | documented as a limitation |

**Correlation with rating** (Pearson r): `acpl_opening` −0.51, `acpl` −0.44, `opp_acpl` −0.43, `blunder_rate` −0.36, `acpl_middlegame` −0.35, `near_best_rate` +0.35, `time_first10` −0.24, `is_white` 0.00, `score` +0.01. The mean rating falls from 2142 in the best fifth of opening ACPL to 1144 in the worst. Most feature-vs-rating curves are steep at low ratings and flat above about 2300, which is why the tree models beat the linear ones.

**Dataset source and the brief.** The MLE brief asks for a Kaggle or UCI dataset. We used the official Lichess Open Database (CC0) because Kaggle's chess datasets have 2,000–60,000 games and no clock times or engine evaluations, and Kaggle hosts subsets of this same database. Be ready to explain this, and confirm the instructor accepts it.

### 11.2 Hyperparameter tuning with grouped cross-validation (`submission/code/tune.py`)

Sections 4.4–4.7 used hand-set hyperparameters. The brief requires tuning at least two models with cross-validation, so we added it:

- **Method:** 3-fold `GroupKFold`, grouped by game, on 60,000 training games (120,000 rows) drawn from the training split only. The test split was not touched during tuning. Ridge used a full grid; the tree models used a seeded random search that always includes the hand-set configuration. Random-forest candidates used 100 trees in CV and 300 in the final fit. The script reuses `elo/train.py`'s split, features and pipeline, so the numbers are comparable.
- **Ridge:** α ∈ {0.01 … 10,000}. CV MAE is 335.4 for every α ≤ 10, then rises (339 at 1,000; 355 at 10,000). The penalty has nothing to fix with 827k rows, which is why ridge = linear. We kept α = 10.
- **Random forest:** max_depth {8, 12, 16} × min_child_weight {5, 20, 50} × colsample_bynode {0.3, 0.5, 0.8}, 8 configurations. Best: depth 16, min_child_weight 5, colsample 0.8 (CV 307.2 ± 1.7 vs 312.4 for the hand-set one). **Test MAE improved from 306.1 to 296.5** (RMSE 373.2, R² 0.630).
- **Gradient boosting:** n_estimators {400, 800, 1200} × learning_rate {0.03, 0.05, 0.1} × max_depth {6, 8, 10} × min_child_weight {5, 20, 50} × subsample {0.7, 0.8, 1.0} × colsample_bytree {0.6, 0.8, 1.0}, 10 configurations. The best (1200 trees, lr 0.03, depth 8, mcw 5, subsample 0.7, colsample 0.6) reached CV 284.0 ± 1.0; the hand-set one reached 284.5 ± 1.1. **Selection rule: when two configurations are within one CV standard deviation, keep the cheaper one**, so the hand-set 800-tree model stays. Both were scored once on test afterwards as a check: 277.6 vs 277.8, so the difference is noise.
- **Over- and underfitting seen in CV:** depth-10 boosting at lr 0.1 overfits (CV 296.2); 400 shallow trees underfit (287.1).
- Results: `submission/code/tuning_results.json`. Validation MAEs are higher than test MAEs because each CV model trains on 80,000 rows rather than 827,206.

**Final comparison table (all time controls):**

| Model | Hyperparameters | CV MAE | Test MAE / RMSE / R² |
|---|---|---|---|
| Baseline (mean) | – | – | 525.8 / 613.2 / 0.000 |
| Linear | – | ≈ 335.4 | 336.4 / 416.6 / 0.538 |
| Ridge | α = 10 | 335.4 | 336.4 / 416.6 / 0.538 |
| Random forest (tuned) | depth 16, mcw 5, colsample 0.8, 300 trees | 307.2 | 296.5 / 373.2 / 0.630 |
| **Gradient boosting (selected)** | 800 trees, lr 0.05, depth 8, mcw 20, subsample 0.8, colsample 0.8 | 284.5 | **277.6 / 352.8 / 0.669** |

### 11.3 Error analysis on the test predictions (`submission/code/preds.py`)

The selected model was retrained on CPU to get per-row test predictions (MAE 277.7, matching the GPU run's 277.6). Summary in `submission/code/preds_summary.json`.

- **Accuracy bands:** 44% of test rows are within 200 Elo of the true rating, 75% within 400, and 9.0% are off by more than 600.
- **Regression toward the mean:** the slope of predicted on true rating is 0.67, so every estimate moves about a third of the way to the mean. The mean bias (predicted − true) is +392 at 400–599, +136 at 1200, −25 at 1600, −155 at 2000, −318 at 2600 and −478 at 3000.
- **Longer games are rated better:** MAE 298 / 284 / 278 / 264 / 237 for ≤ 20 / 21–30 / 31–40 / 41–60 / 60+ moves. Games that reached move 31 score 267 vs 288. Draws are rated best (246 vs 277 for losses and 281 for wins) likely because drawn games tend to be long and evenly played.
- **The largest errors are not a special kind of game.** The 18,553 rows off by more than 600 are split almost evenly between over- and under-estimates (48% / 52%), and their average features are close to the overall average (opening ACPL 32 vs 36; length 32 vs 34 moves). These are players having an unusually good or bad day: noise a one-game model cannot remove, and the reason multi-game averaging is the main future improvement.
- **Linear models win only in the middle:** in the 1400–1999 bands linear regression's MAE is lower than gradient boosting's (217 vs 248 at 1600–1799), because it pulls every prediction hard toward the middle, which costs it heavily everywhere else.
- **Shared vs per-speed models:** the shared all-time-control model scores 297 / 278 / 256 on bullet / blitz / rapid test rows, the same as the dedicated models (296 / 278 / 257). Specialising adds no accuracy; we keep per-speed models to match lichess's separate rating pools.
