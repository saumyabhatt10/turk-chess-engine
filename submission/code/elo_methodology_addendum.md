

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
