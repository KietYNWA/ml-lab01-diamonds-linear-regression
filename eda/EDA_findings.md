# EDA findings: diamonds

> **Note on authorship.** The notebook and this summary were drafted with an AI assistant as a starting point. The lab allows AI tools only as a reference, so the team must rerun the notebook, understand every cell, rework it, and rewrite these findings in its own words before anything goes into the report.

Source of every number: the outputs of `01_EDA_diamonds.ipynb` (Run All to reproduce). It runs on the **80% training part only** (`USE_TRAIN_ONLY = True`; seed 20261127), so the test part stays unseen. The data-cleaning rules and the consistency checks on the measurements do not use the target and use all rows. **No model is chosen in this notebook.**

Variable definitions were checked against the ggplot2 reference page for `diamonds`: colour runs from D (best) to J (worst), clarity from I1 (worst) to IF (best), `x`, `y`, `z` are in mm, and `depth = 2z/(x+y)`. The page does not say where the data come from. Provenance, from other sources: Hadley Wickham wrote on the R-help list that he scraped diamondse.info with a script in February 2007; a Zenodo record says 2008. The two disagree, so cite "2007 to 2008". The `cut` order is the dataset's own ordering, not an official grading scale.

| # | Finding (measured on the training part unless stated) | Where | What it means for the choice of models |
|---|---|---|---|
| 1 | 53,940 rows, no missing values, 146 exact duplicates, 20 rows with a zero in x, y or z, 3 rows with y or z above 20. 168 distinct rows removed (one row is both a duplicate and zero-size), 53,772 left (all rows). | section 1 | Clean first, then split, so duplicates cannot sit in both train and test. |
| 2 | About 60 rows have measurements that contradict each other: 48 with the recorded `depth` more than 2 away from 2z/(x+y), 34 with `carat` more than 15% away from what the volume x·y·z implies (for example `z` equal to `carat`, or depth 43 when the dimensions give 63). (All cleaned rows.) | section 1 | Keep, report as a limitation, and check in notebook 02 that dropping them changes no decision (it does not). |
| 3 | Price is right-skewed (skewness 1.62); log(price) is nearly symmetric (0.12). Carat is also skewed (1.10) and log(carat) is nearly symmetric (0.09). | section 2 | Both variables behave better on the log scale. |
| 4 | Box-Cox profile: the best power for price is λ = −0.02, practically the log; the log-likelihood is −245,878 at λ = 0 against −267,562 at the square root and −300,646 for raw price. | section 5 | The log is the right power transformation of price. |
| 5 | A raw-price linear fit breaks the usual error assumptions: residual standard deviation ranges from about 236 to 2,561 across fitted-value deciles (about 11 times), residual excess kurtosis is 9.5, 10.6% of fitted prices are below zero. The log-log fit has a flat spread (0.11 to 0.18), excess kurtosis 2.8, and a Q-Q plot close to a straight line. | section 5 | Raw price only as a baseline; the main models predict log(price). |
| 6 | x, y, z carry almost the same information as carat: correlation 0.98 with carat, VIF about 474, 486 and 368 for x, y, z (carat 25, depth 6.7, table 1.2). R² of log(carat) on log(x·y·z) is 0.998, so carat behaves like a volume. Without x, y, z every VIF is at most 1.6. | section 4 | Leave x, y, z out of the main models. |
| 7 | Grades are confounded with carat: the cheapest cut by mean price is Ideal (3,437) and the cheapest clarities are VVS1 (2,500) and IF (2,762), because those groups have smaller stones (mean carat 0.70, 0.50, 0.50). Spearman correlations of price with the grade codes are all negative (−0.09, −0.15, −0.21). This is Simpson's paradox (textbook: definition in the Part II introduction, example in section 8.8). | section 3 | Model the grades together with carat; interpret only from the multivariable model. |
| 8 | Given carat, the grades have the expected sign but the steps between levels are unequal. Clarity: I1 to SI2 is +0.43 in log price, later steps 0.03 to 0.13. Colour: three steps of about 0.1, then near-flat steps. Cut: Premium is not above Very Good. (Rough estimates: the grades are correlated with each other.) | section 7 | Equal-spacing integer coding is not supported; prefer dummy variables and confirm by cross-validation. |
| 9 | The straight log-log fit leaves a wave in carat: mean residual by log(carat) group ranges from −0.12 to +0.10. Carat is heaped at round numbers (1.00: 1,248 rows, 1.01: 1,773, 0.99: 17). | sections 2 and 6 | A straight line in log(carat) is not enough; try a flexible shape and compare by cross-validation. |
| 10 | The slope of log(price) on log(carat) differs by group: clarity I1 1.54 against 1.78 to 1.85 for the others; cut Fair 1.50 against 1.66 to 1.73; colour 1.70 to 1.77 (no pattern). | section 6 | Possible interactions of carat with cut or clarity; test by cross-validation. |
| 11 | No diamond is priced between $1,460 and $1,540 (one analysis attributes the gap to a scraping problem; that source is secondary). The price range also ends sharply: 246 rows at or above $18,000 (maximum $18,823, 77 rows at or above $18,500), median carat 2.03 for the latter. No source we found says the top is a cap. | section 2 | Do not extrapolate beyond the observed range; predictions near the ends may be biased (notebook 02 shows over-prediction of cheap and under-prediction of expensive stones); state as a limitation. |
| 12 | A random 80/20 split (seed 20261127) looks representative: mean price 3,923 against 3,878, median carat 0.70 in both, share of Fair 3.0% against 3.2%, of I1 1.4% in both. | section 8 | Use this split for the final evaluation. |

The decisions that follow from these findings, tested by cross-validation on the training part, are in `MODEL_DECISION.md` and notebook 02.

## What the EDA does not settle
- Whether the rows are independent: the file has no ID, time or group column, so this stays an assumption.
- Whether `depth` and `table` help: not an EDA question (notebook 02 shows they do not).
- Whether regularisation helps: needs the richer models first (notebook 02 shows it does not).
- How large the effect of the price cut-offs is on the coefficients.

## Notes for whoever extends this EDA
- `01_EDA_diamonds.ipynb` is a starting point. Read it, rerun it, change it, and add your own plots before using any figure in the report.
- Only `pandas`, `numpy` and `matplotlib` are required.
- VIF values depend on which columns are included; the notebook computes them with an intercept.
