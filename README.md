# Diamond pricing – Lab 01, Linear Regression

CSC14005 – Machine Learning, class 24KHMT2. We predict the price of a diamond (USD) from its weight and three grades (`carat`, `cut`, `color`, `clarity`) with five linear-regression models (M1 to M5), and ship the result as a Streamlit app.

| Deliverable | Where |
|---|---|
| **Demo video** (about 2 min 40 s, Vietnamese voice-over and subtitles) | https://drive.google.com/file/d/1c77lviLXW00UsknVe4gWhsVVuKB1H_jZ/view?usp=drive_link |
| **Source code** | this repository: https://github.com/KietYNWA/ml-lab01-diamonds-linear-regression |
| **Dataset** | `data/raw/diamonds_openml_42225.csv` (raw) and `data/processed/` (cleaned train and test files), both in this repository |
| **Environment file** | `requirements.txt` (exact versions) |
| **Report (PDF)** | submitted on Moodle with the zip file |

<!-- TO DECIDE before submitting: the GitHub repository is currently PRIVATE (checked with `gh repo view`), so the source-code link above does not open for the graders. Make the repository public, or replace that row with 'complete source code in the submission archive'. -->

Dataset: `diamonds` (ggplot2 / OpenML 42225), 53,940 rows. After cleaning, 53,772 rows remain, split 80/20 into 43,017 for training and 10,755 for testing (seed 20261127).

## Results at a glance
The test part was scored once, at the end. Cross-validation (5 folds) ran on the training part only.

| Model | What it is | CV MAE (USD) | Test MAE (USD) | Test R² |
|---|---|---|---|---|
| M1 | OLS on raw price | 851 | 864 | 0.904 |
| M2 | OLS on log price, log carat, integer grade codes | 458 | 463 | 0.940 |
| M3 | log-log OLS with dummy grades | 399 | 405 | 0.961 |
| M4 | log price, 30-knot cubic spline in log carat, dummy grades | 360 | 366 | 0.970 |
| M5 | M4 plus an interaction between log carat and cut | 358 | 364 | 0.969 |

M4 and M5 are about equal in USD. M1 can predict a negative price for small, low-grade stones; the log-price models cannot. Prices are those of the dataset, not current market prices, and the models extrapolate poorly beyond the observed carat range. `eda/MODEL_DECISION.md` explains how the five models were chosen.

## Run the app
Python 3.11 or newer. Run these commands from the repository root.

Linux and macOS (bash):
```bash
python3 -m venv .venv-app
.venv-app/bin/python -m pip install -r requirements.txt
.venv-app/bin/python -m streamlit run app.py
```
Windows (PowerShell):
```powershell
python -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-app\Scripts\python.exe -m streamlit run app.py
```
The app opens in the browser (by default at http://localhost:8501). To open the notebooks, replace `streamlit run app.py` with `jupyterlab`. To run the tests, replace it with `unittest discover tests -v` (59 tests, about 20 to 45 seconds).

### What the app does
- **Predict**: choose M1 to M5 and set carat, cut, color and clarity to see the predicted USD price. M2 to M5 also show a 95% prediction interval for one stone; M1 has none because its raw-price prediction can be negative. A chart varies one input (carat by default) with the other three held fixed. Below it, the same stone is priced with all five models, and *What drives this price* shows how much each input moves the price against a reference stone. *Sample stone* fills in one of five common stones.
- **Explore**: observed prices in the training set.
- **Compare models**: saved test scores or mean 5-fold validation scores.
- **Coefficients and tests**: coefficients, t-tests and fit statistics of each model, with HC3 standard errors.
- **About**: the data, the split, the models and their limits.

**Links, measured coverage and warnings.** A link can open *Predict* on a given stone, for example `http://localhost:8501/?model=M2&carat=1.5&cut=Ideal&color=E&clarity=VS1&sweep=color`. The parameters are `model` (M1 to M5), `carat` (a number inside the carat range of the training part), `cut`, `color` and `clarity` (levels spelled as in `common.LEVELS`, `Very+Good` for Very Good) and `sweep` (the varying input: carat, cut, color or clarity); an invalid value is ignored, and the link is read once, when the page opens, and never written back. Next to the 95% interval of M2 to M5 the app shows the measured coverage over all test stones, the share of test stones whose price lies inside their own interval (94.9% for M2 and M4, 94.6% for M3 and M5). When the coverage of the chosen stone's cut, color or clarity level lies more than two binomial standard errors below 95% for the chosen model (2·√(0.95·0.05/n), n being the number of test stones of that level), it adds the share of that level, lowest first, for example `clarity I1 test stones: 55.4%` with M2; *About* names these levels under *Limits*. Both come from `models/results/extras.json` (keys `interval_coverage_test` and `interval_test_part.by_group`), which `models/evaluation_extras.ipynb` writes; without that file neither is shown. A yellow *Extrapolation* warning appears when the chosen weight lies outside the observed carat range of the three grades, when the three grades never occur together in the training part, or when the predicted price or an end of its interval leaves the training prices (326 to 18,823 USD); its last sentence says what the reason means: no training stones there, or no training stone with such a price. For M1 a negative price keeps its own warning, and the reasons become a note. `predict()` refuses a grade level that is not in `common.LEVELS` with a ValueError, instead of giving it a wrong code.

The app loads M3's fitted pipeline. For M1, M2, M4 and M5 it reads the fitted coefficients from the notebooks' result files, rebuilds the M4/M5 spline basis from the training carats and applies the saved Duan factors for the log-price models. It never refits a model or scores the test set.

## Repository layout
| Path | What |
|---|---|
| `data/raw/diamonds_openml_42225.csv` | Raw data, never edited |
| `data/processed/diamonds_train.csv`, `diamonds_test.csv` | Cleaned data, already split. Built by `python common.py`, never edited by hand |
| `common.py` | Shared code: loading, cleaning, split, folds, metrics, Duan factor, pipeline and CV helpers |
| `eda/01_EDA_diamonds.ipynb` | Exploratory analysis (training part only) |
| `eda/02_Model_selection.ipynb` | How the five models were chosen (cross-validation on the training part) |
| `eda/EDA_findings.md`, `eda/MODEL_DECISION.md` | Short summaries with the numbers; read these first |
| `models/M1_…ipynb` to `models/M5_…ipynb` | One notebook per model: fit, diagnostics, CV, test score (scored once) |
| `models/results/m1.json` to `m5.json`, `models/results/m3.joblib`, `models/m4.joblib` | Saved results and fitted models used by the app |
| `models/evaluation_extras.ipynb`, `models/results/extras.json`, `models/tables/`, `models/figures/extras_*` | Tests and checks of the five fitted models that the report needs and no model notebook keeps (it rebuilds M1 to M5 and stops if a coefficient differs from the saved one): overall and nested F tests with HC3 versions, the forward and backward selection of notebook 02 as one table, residual and influence plots of M2 to M5, calibration by predicted price, an independence probe, delta-method intervals for the cut effects of M5 and, on the test part (read once, in the last cells), the coverage of the app's 95% interval and a bootstrap of M5 − M4. Every number goes to `extras.json`, nine LaTeX tables for the report to `models/tables/`, three figures (PNG and PDF) to `models/figures/`. Owner: Quân |
| `app.py`, `assets/`, `.streamlit/` | The Streamlit app |
| `tests/` | Unit tests for the data files, the metrics and the app's predictions, links, interval coverage, warnings and input check |
| `tools/package_submission.py`, `SUBMISSION_CHECKLIST.md` | Builds and checks the submission archive `Group 13.zip`; the steps before uploading it to Moodle. Script: Quân; checklist: Đức (first version by Quân) |
| `tools/run_all.py` | Reruns everything in a temporary copy (data check, every notebook, the report's tables and numbers, the tests) and compares every number in `models/results/` with the saved files. Owner: Quân |
| `colab/` | Notebook and guides to run `tools/run_all.py --fresh` on Google Colab (`colab/README.md`; Vietnamese guide `colab/HUONG_DAN_COLAB_vi.md`). Owner: Quân |
| `requirements.txt` | Pinned Python packages |

Notebooks import `common.py` from the repository root, so open them from inside the repository (`eda/` or `models/`). Each notebook runs top to bottom with *Restart Kernel and Run All Cells*. To rebuild the processed files, run `python common.py`; to check that they match a fresh build, run `python common.py check`.

## Reproducibility notes
- **One data set for everything.** All notebooks load the data through `common.py` (`load_train()`, `load_test()`; notebooks 01 and 02 also use `load_raw()` and `masks()` to document the data quality, and `models/evaluation_extras.ipynb` uses `load_raw()` only to describe the row order of the raw file). The cleaning drops 168 of 53,940 rows (146 duplicates, 20 zero-size rows and 3 outliers, with one row counted twice).
- **The test part is scored once.** `load_test()` appears only in the last cell(s) of a notebook (in `models/evaluation_extras.ipynb`: section 8, its last cells), never to choose anything. Everything that learns from data (encoders, spline knots, smearing factor) is fitted inside each training fold, using `common.folds()` (5 folds, `random_state=0`).
- **M4 and saved models.** `models/m4.joblib` was saved with scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6, pandas 3.1.2 and joblib 1.6.0 (Python 3.12.14); the bundle records these in `bundle["versions"]`. With `models/results/m4.json` present, *Run All* checks the saved predictions and the cross-validation and reuses the recorded test scores; if the binary is missing, the notebook rebuilds it from the training data. M3 behaves the same way with its own files.
- **Load `.joblib` files only from this repository.** Joblib uses pickle and can run code when it loads an untrusted file. Install the pinned versions in `requirements.txt` before loading them.

## Checks and the submission archive
**Tests.** `python -m unittest discover tests -v` checks the processed files against a fresh build, the split and the folds, the metrics, the AIC/BIC helper, and the app's predictions and 95% interval against the saved results, plus its links, the measured coverage (over all test stones and by grade level), the extrapolation warning and the input check (59 tests, about 20 to 45 seconds).

**Check everything at once.** `python tools/run_all.py` copies the repository (without the files that `.gitignore` keeps out of git) to a temporary folder and there runs `common.check()`, every notebook top to bottom from empty outputs (in a new kernel of the same interpreter), `report/make_figures.py` (only if a `report/` folder exists), whose tables and numbers in `report/generated/*.tex` must come back equal to the files there (as text, line endings ignored), and the tests; then it compares every number in `models/results/*.json` with the saved files (relative tolerance 1e-6; package versions and the floating-point agreement checks of `extras.json` are not compared). It changes nothing in the repository (it hashes every file before and after the run to check); the report goes to `run_all_report.md` in the current folder, a name that git ignores. With `--fresh` it first deletes the saved results and model files in the copy, so every number, the test scores included, is recomputed from the data; on a Windows machine a `--fresh` run took about 2 to 6 minutes. It needs nbclient, nbformat and ipykernel, which JupyterLab installs. To run it on Google Colab, see `colab/README.md`.

**Submission archive.** `python tools/package_submission.py --report <final PDF> --video <demo MP4> --verify` writes `Group 13.zip` at the repository root, with everything the brief asks for under one folder `Group 13/` (the report PDF given with `--report`, and the report's LaTeX source if a `report/` folder exists locally; folders whose name starts with "." other than `.streamlit/`, `report/build/` and LaTeX by-products stay out) and a `LINKS.md`, which gives the dataset links, says that the complete source code is in the archive and lists an online copy only when it is given: `--video-url LINK` for the video, and `--code-url LINK` for the code, only if the repository is made public (it is private). Before building it checks the data (`common.check()`), the result files and every notebook (an error output stops it; outputs not saved from one top-to-bottom run give a warning); afterwards it reads every file back from the archive, and `--verify` runs `common.py check` and the tests in an extracted copy. `--draft` writes `Group 13 (draft).zip` without the report and the video, for a trial run. The steps around it are in `SUBMISSION_CHECKLIST.md`. Never commit the archive, the PDF or the video.

The report itself is not stored in this repository: its PDF goes into the archive through `--report`.

## Team
| Member | Part |
|---|---|
| Dương Anh Kiệt | Cleaning, EDA, M1, main report (Problem, Data, integration), final integration of the repository |
| Nguyễn Quang Vinh | Shared module `common.py` (pipeline and CV helpers), M3, Evaluation section |
| Trần Vinh Quang | M4, Streamlit app, Application section |
| Tạ Văn Đức | M5, demo video, `requirements.txt`, packaging checklist, Conclusion, References |
| Lê Đình Minh Quân | M2 (review and extension of Kiệt's first version), `models/evaluation_extras.ipynb`, the app's links, measured coverage, warnings and input check, `tools/package_submission.py` and the first `SUBMISSION_CHECKLIST.md`, `tools/run_all.py` and `colab/`, the final read-through of the report and its fixes |

`CONTRIBUTIONS.md` lists the files and deliverables of each member.
