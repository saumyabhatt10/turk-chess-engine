# Elo Predictor – MLE Final Presentation & Demo

Slide order follows section 20 of the brief (problem → dataset/EDA → preprocessing and features → models → tuning → evaluation → error analysis → final model/demo → limitations). About 12 slides; the figures are in `figures/`.

---

### 1. Problem & motivation
- Predict a player's lichess rating from **one game**: a regression task with target `elo` (400–3468).
- Use: rating new players, explaining strength ("your opening play is ~1300 level"), and the Elo panel of our chess app.

### 2. Dataset
- Lichess Open Database, July 2026: 89.3M games, 29 GB, CC0. Link: database.lichess.org.
- Why not Kaggle chess sets: 2k–60k games, usually no clocks or engine evaluations.
- `mle_time_controls.png`: the top 5 time controls = 79.5% of games.

### 3. Data quality & sampling
- 10.4% of games have engine evaluations; 0.96% lack rating changes; 0 duplicates.
- Filters: top-5 time controls, normal/time-forfeit endings, finished, has evaluations, ≥ 20 plies.
- Balanced sampling: ≤ 5,000 games per (time control × 100-pt band) → 517,004 games → 1,034,008 rows.
- `mle_rating_distribution.png` (natural vs balanced).

### 4. EDA
- `mle_features_vs_rating.png`: opening ACPL falls from ~75 at 600 to ~12 at 2500; the curves flatten at the top, so the relationships are non-linear.
- `mle_correlations.png`: strongest signals are opening ACPL (−0.51), opponent ACPL (−0.43) and blunder rate (−0.36).

### 5. Preprocessing & feature engineering
- Per-move centipawn loss and lichess accuracy; ACPL by phase; error-mark rates; style; time features as fractions of total time.
- Leakage: opponent rating and RatingDiff excluded; split by game.
- Median imputation (`acpl_endgame` is missing in 49% of rows because the game ended early), scaling for linear models only, one-hot encoding of time control and 50 opening families.

### 6. Feature selection
- `mle_redundancy_heatmap.png`: removed plies, acpl, accuracy, median_cpl, three opponent duplicates, base_time and increment → 21 numeric + 2 categorical features.
- Cost +4 Elo MAE; gain: readable coefficients (before: moves −266 / plies +266).

### 7. Models
Baseline mean · linear · ridge · random forest (XGBoost, 300 trees) · gradient boosting (XGBoost). Why each one: see report §7.

### 8. Hyperparameter tuning
3-fold GroupKFold CV on 60k training games (120k rows), test set untouched. Ridge: α irrelevant up to 10. RF: depth 16 → CV 312 → 307, test 306 → 296.5. GB: hand-set config within 0.5 Elo (half an SD) of the best of 10, so we keep the cheaper one (test 277.6 vs 277.8). Table from report §10.

### 9. Evaluation & comparison
Comparison table (report §11) + `mle_model_comparison.png`. Headline: GB test MAE ≈ 278 vs baseline 526, R² ≈ 0.67; rapid 257 < blitz 278 < bullet 296.

### 10. Error analysis
`mle_error_by_band.png` + `mle_pred_vs_actual.png`: regression toward the mean (≈ 250 error at 1400–2000, 400+ at the extremes). `mle_learning_curve.png`: flat after 300k rows. Engines rated 160–430 too low (out of distribution).

### 11. Interpretation
`mle_feature_importance.png`: opening ACPL 39%, opponent ACPL 12%, time features ≈ 17%. `mle_ridge_coefficients.png`: strong players spend time unevenly. SHAP explanations per prediction in the app.

### 12. Limitations & future work
One-game noise; only analysed games; engines out of distribution; per-speed models not re-tuned. Next: multi-game averaging, a model without opponent features, prediction intervals.

### Demo script
1. `python website.py` → localhost:8000 → **Elo predictor**.
2. Paste a lichess PGN of a team member's recent game (prepare it in advance) and show both estimates, the per-move graph and the "why these numbers?" SHAP list. Compare with the real ratings shown alongside.
3. **Play a friend** (or Play vs Turk), 3|0: show the estimate updating after each move (toggle "show Elo").
4. Mention the engine limitation using an arena game.

---

## Viva preparation (section 19 of the brief)

| Likely question | Short answer |
|---|---|
| Why regression, not classification? | The target is a continuous rating; rating bands would throw away ordering and precision. |
| Why MAE as the main metric? | It is in Elo points and reads directly as "off by N". RMSE is reported for large errors, R² for comparing groups with different spread. |
| Why balance the ratings? | On the natural bell curve the model learns to predict about 1650 for everyone; balancing forces it to learn the extremes. MAE values are therefore not comparable with unbalanced studies, while R² is. |
| How do you prevent leakage? | Opponent rating and RatingDiff are excluded; the split is by game (both rows on the same side); imputer, scaler and encoder are fitted inside a Pipeline on training data only; the test set was scored once, after tuning on CV folds. |
| Why median imputation? | CPL distributions are right-skewed; NaN means "phase not reached", and the median is a neutral value. Trees could also split on missingness. |
| Why scale only for linear models? | Ridge's penalty and coefficient comparison need common units; tree splits are invariant to monotone scaling. |
| Why does ridge equal linear? | 827k rows vs ~70 columns gives very little variance, so there is nothing for the L2 penalty to remove. |
| Over- or underfitting? | The learning curve is flat, so the model is not data-limited. In tuning, depth-10 boosting at lr 0.1 overfit (CV 296) and a 400-tree shallow model underfit (287); depth 8 at lr 0.05 sits between. The remaining error is noise from having only one game. |
| Key hyperparameters of GB? | n_estimators, learning_rate (shrinkage), max_depth (interaction order), min_child_weight (leaf size), subsample / colsample (randomness against overfitting), reg_lambda (L2 on leaf weights). |
| Why exclude the opponent's rating but keep the opponent's ACPL? | Rating is (almost) the answer and unavailable for engines; ACPL is visible in the game itself. |
| Why are engines underrated? | Distribution shift: human-only training, opp_acpl couples the two estimates, unusual clock and opening behaviour, missing clocks. |
| Who wrote what? | [Each member: name the scripts and sections you own.] |
