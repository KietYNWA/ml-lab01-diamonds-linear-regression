# Model decision (Step 1b)

Every number below comes from the outputs of `02_Model_selection.ipynb`, except the table in "Information criteria on one scale", which `common.price_scale_criteria()` computes from `models/results/`. The dollar-scale table comes from its section 10b, and the F tests from its section 10c.

## How the choice was made
- Same cleaning as the EDA (53,772 rows). One 80/20 split with seed 20261127: 43,017 training rows, 10,755 test rows. The two parts are stored in `data/processed/` and loaded with `common.load_train()` and `load_test()`.
- **Keep this split for the final evaluation.** The final test must use the same split: load it with `common.load_test()`. A different 80/20 split would put rows that were cross-validated during selection into its test part and make the final numbers optimistic.
- **The test part was never used to choose anything.** Final scores for the individual models are saved in `models/results/`. The comparisons below use 5-fold cross-validation on the training part, on shared folds. Earlier quick probes looked at a different split (seed 42), so do not reuse seed 42 for the final test.
- Score: CV RMSE of log(price) (mean and standard error over folds), plus CV MAE in dollars and MAPE. The Duan smearing factor (Duan 1983) is fitted inside each training fold.
- Rule fixed before running: among candidates within one standard error of the best, take the one with the fewest parameters (the "one-standard-error rule", Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, section 7.10; check the wording against the book).
- Added after the first results (a forking-paths risk, see also Cawley and Talbot 2010 on over-fitting the selection criterion): the candidate list for the carat term was widened (more knots, steps at round carats), and the decision on `depth` and `table` was added because it had never been tested. The final test part is the honest check.

## Result of each decision
| Decision | Evidence (CV on the training part) | Choice |
|---|---|---|
| Response | Raw-price OLS (M1): MAE $851, MAPE 48.6%. Log price with the same integer grades (M2): MAE $458, MAPE 11.6%. Note that M1 → M2 changes two things at once (price and carat are both logged), so this gap is not the effect of log(price) alone. The evidence that isolates the response is the Box-Cox power (λ = −0.02, EDA finding 4). | log(price) |
| Grade coding | RMSE(log) 0.1340 with dummies against 0.1466 with integer codes (standard error 0.0007 for M2). | dummy variables |
| `depth`, `table` | Straight carat + dummies: 0.1340 with or without them. On spline 30 + carat × cut: 0.1160 with both, 0.1162 without. Forward and backward selection by AIC and BIC (textbook section 8.4) keep only carat, cut, color, clarity. | left out |
| Carat form | Straight 0.1340; cubic 0.1265; spline with 12 / 20 / 30 / 40 / 60 knots: 0.1203 / 0.1193 / 0.1185 / 0.1183 / 0.1182. Steps at every 0.1 carat on a cubic: 0.1190. | cubic spline in log(carat), 30 knots |
| Interactions | None 0.1185; carat × cut 0.1162; carat × clarity 0.1180; carat × color 0.1185; clarity + cut + color 0.1157. | carat × cut only |
| Regularisation | Ridge on the richest design: same CV RMSE as OLS (0.1157), gap between training and CV error 0.0003. | not used |
| x, y, z | Adding log(x·y·z): 0.1159; adding x, y, z: 0.1156; against 0.1162 without. The best gain (0.0006) is about one unpaired standard error, so this is borderline for the rule; it is practically tiny and the dollar MAE hardly moves ($356 and $359 against $358). | left out |

## The five models that follow (inputs: carat, cut, color, clarity)
| # | Model | CV RMSE(log) | CV MAE | CV MAPE |
|---|---|---|---|---|
| M1 | OLS on raw price, integer grades | not defined | $851 | 48.6% |
| M2 | log price on log carat, integer grades | 0.1466 | $458 | 11.6% |
| M3 | M2 with dummy grades | 0.1340 | $399 | 10.6% |
| M4 | M3 with a 30-knot cubic spline in log carat | 0.1185 | $360 | 9.3% |
| M5 | M4 plus carat × cut | 0.1162 | $358 | 9.1% |

## Metrics on the dollar scale (lab §3.3 names MAE, MSE, R²; RMSE = √MSE)
RMSE(log) is not defined for M1, so the table above cannot compare all five. Same 5 folds, same Duan factor fitted inside each training fold; mean over folds. Source: notebook 02, section 10b.

| # | CV MAE ($) | CV RMSE ($) | CV R² ($) | CV R² (log price) |
|---|---|---|---|---|
| M1 | 851 | 1,227 | 0.9042 | not defined |
| M2 | 458 | 953 | 0.9420 | 0.9790 |
| M3 | 399 | 798 | 0.9595 | 0.9825 |
| M4 | 360 | 691 | 0.9696 | 0.9863 |
| M5 | 358 | 694 | 0.9693 | 0.9868 |

M5 beats M4 on the log scale (RMSE 0.1162 against 0.1185, paired difference 0.0024 in 5 of 5 folds), but not on the dollar scale: RMSE $694 against $691, R² 0.9693 against 0.9696, MAE only $2 lower. Say in the report that M5's gain shows up on the log scale (it improves 5 of 5 folds) and not in dollars.

## Information criteria on one scale
AIC and BIC (n·log(RSS) + 2k, and + k·log n) can only be compared between models with the same response, so M1 (price) and M2 to M5 (log price) cannot be set side by side as saved. Adding 2·Σlog(price) to the log-price models turns their likelihood into a likelihood of price (change of variable), which puts all five on one scale. Computed on the training part by `common.price_scale_criteria()`; lower is better.

| # | k | AIC | BIC | ΔAIC | ΔBIC |
|---|---|---|---|---|---|
| M1 | 5 | 1,070,836 | 1,070,879 | 127,404 | 126,987 |
| M2 | 5 | 963,478 | 963,521 | 20,045 | 19,629 |
| M3 | 19 | 955,722 | 955,886 | 12,289 | 11,995 |
| M4 | 49 | 945,193 | 945,617 | 1,760 | 1,726 |
| M5 | 53 | 943,432 | 943,892 | 0 | 0 |

Both criteria rank the models M5 < M4 < M3 < M2 < M1, so the extra 4 parameters of M5 are paid for even by BIC, the stricter one. This agrees with the paired folds above. Two cautions for the report: the numbers assume Gaussian errors, and the residual spread changes with price (Breusch-Pagan rejects), so read the gaps as an ordering and not as exact evidence. M1 is the weakest case because its errors are most clearly unequal.

## How to read the coefficients (lab §3.3)
- **M3 is the model for interpreting coefficients.** The coefficient of log(carat) is an elasticity: a 1% larger carat goes with about β% higher price (β is the log(carat) coefficient), holding the grades fixed. Each grade dummy is a premium over its reference level (the first level of each grade: Fair, J, I1), read as exp(β) − 1, holding carat and the other grades fixed.
- **M4 and M5:** the color and clarity dummies are read the same way as in M3, and so are the cut dummies in M4. The M5 cut dummies are different (see the next point). The carat effect is read from the fitted curve (price against carat with the grades fixed), not from the ~30 spline coefficients, which mean nothing one by one. The carat block is tested jointly with F tests (notebook 02, section 10c): all four tests give p < 1e-16, which with 43,017 rows only says the effects are not zero; the size of each gain is judged by cross-validation.
- **log(carat) is centred** (its mean subtracted) in M2 to M5 (M1 uses raw carat). So in M5 the cut dummies are the cut effects at the average log(carat), and the carat × cut terms change the slope for each cut away from that point. State this next to any M5 cut coefficient, or it will be misread as the effect at carat = 1.
- Interpret from these model outputs only; the lab does not allow outside domain knowledge in the interpretation.

## How solid it is
- **Paired differences** between consecutive models (mean, paired standard error, folds improved): M2→M3 0.0126 (0.0003, 5 of 5); M3→M4 0.0154 (0.0002, 5 of 5); M4→M5 0.0024 (0.0001, 5 of 5); cubic polynomial → 30-knot spline 0.0079 (0.0002, 5 of 5); 30 → 60 knots 0.0003 (0.0001): a visible but practically tiny gain for 30 more parameters.
- **Stability:** five different fold shuffles change every score by 0.0001 or less and keep the same order.
- **Cross-check:** AIC and BIC (in-sample) fall at every step of the ladder; forward and backward selection by AIC and BIC end with the same four variables.
- **Calibration:** without the Duan smearing factor the total predicted price is 0.8% too low; with it, 0.15%. By decile of the actual price the ratio predicted/actual runs from 1.07 (cheapest) to 0.97 (most expensive); MAPE 7% to 11%. This slope cannot be read as a bias: grouping by the outcome creates it, since a simulated model that is calibrated by construction shows it too (a simulation, not a formal test). Grouped by the predicted price, which measures the real bias, M5 shows no trend from cheap to expensive stones (`models/evaluation_extras.ipynb`, section 6).
- **Prediction interval (95%):** one pair of residual quantiles covers 95.0% overall but only 90.7% in the most expensive decile; quantiles computed within five bands of the predicted value cover 93.6% to 96.2% in every decile (overall 94.9%).
- **Influence:** the largest Cook's distance is 0.035; no row dominates the fit. The most influential rows are mostly small stones of cut Fair.
- **Sensitivity:** each variant is a filter of the training part only (the test part is not touched). Dropping the 49 training rows with inconsistent measurements lowers all scores slightly (M3 0.1335, M4 0.1180, M5 0.1156) and changes no order; dropping the cheapest and most expensive 1% of rows changes no order (0.1340 / 0.1180 / 0.1156); adding back the 116 removed duplicates that copy a training row changes no order (0.1342 / 0.1188 / 0.1164). No source calls the duplicates errors (they may be separate listings), so removing them is a choice that this check shows to be harmless.
- **Fuller alternative to carat × cut** (a separate spline per cut): not better (0.1173 with 12 knots, 0.1165 with 30 knots, with far more parameters).

## Caveats
- One split. The final numbers must come from fitting on the training part and scoring once on the test part, where the ranking may differ.
- The interaction columns use the straight log-carat slope, not the spline.
- The EDA runs on the training part by default (`USE_TRAIN_ONLY = True`); the cleaning rules and the consistency checks use all rows but not the target.
- The prices run from $326 to $18,823 (ggplot2 documentation). Nothing we found says whether the top is a cap. Grouped by the actual price, the model seems to over-predict the cheapest and under-predict the most expensive stones by a few percent, but grouping by the outcome creates that pattern even for a model without bias; grouped by the predicted price, M5 shows no such trend (`models/evaluation_extras.ipynb`, section 6). Do not extrapolate beyond this range.
- The `cut` order (Fair to Ideal) is the dataset's own ordering, not an official grading scale.
- A 30-knot spline has about 30 basis coefficients that mean nothing one by one, so M4 and M5 are read through the what-if curve and the carat block is tested jointly with F tests (notebook 02, section 10c). Alternative: a degree-3 polynomial as M4 (clearly worse: 0.1265); the team keeps the spline as the main result.
