# Lab 01 – Linear Regression on the diamonds data

Predict the price of a diamond (USD) from `carat`, `cut`, `color`, `clarity` with five linear-regression models (M1–M5). Dataset: `diamonds` (ggplot2 / OpenML 42225), 53,940 rows.

In the submission archive `Group 13.zip`, whose folder `Group 13/` holds this repository, the report is `report/Lab01_Group13_Report.pdf`, the demo video is `video/demo_Group13.mp4`, and `LINKS.md` gives the links and where each item of the brief is.

## Where things are
| Path | What |
|---|---|
| `data/raw/diamonds_openml_42225.csv` | Raw data, never edited |
| `data/processed/diamonds_train.csv`, `diamonds_test.csv` | The cleaned data, already split 80/20 (43,017 and 10,755 rows). Made by `python common.py`, never edited by hand |
| `common.py` | Shared code: loads the train and test files, the folds, the metrics, the Duan factor, pipeline/CV helpers |
| `eda/01_EDA_diamonds.ipynb` | EDA (training part only). Owner: Kiệt |
| `eda/02_Model_selection.ipynb` | How the five models were chosen (cross-validation on the training part) |
| `models/M1_raw_price_ols.ipynb`, `models/results/m1.json` | M1 (OLS on raw price): fit, diagnostics, CV, test score (scored once), results file for the report. Owner: Kiệt |
| `models/M2_log_price_ols.ipynb`, `models/results/m2.json` | M2 (OLS on log price, log carat, integer grades, Duan smearing): same sections as M1, plus the book's three variance tests, AIC/BIC, HC3 intervals, the influence of single rows, calibration by predicted price and an interval example. Owner: Quân (first version by Kiệt) |
| `models/M3_log_price_dummy_ols.ipynb`, `models/results/m3.json`, `models/results/m3.joblib` | M3: log-log OLS with dummy grades, diagnostics, CV, recorded test results, saved model. Owner: Vinh |
| `models/M4_log_carat_spline.ipynb`, `models/results/m4.json`, `models/m4.joblib` | M4: log-price OLS with a 30-knot cubic spline in log carat and grade dummies. The notebook includes coefficient inference, diagnostics, a what-if curve, 5-fold CV and the saved test results. Owner: Quang |
| `models/M5_spline_cut_ols.ipynb`, `models/results/m5.json` | M5 adds an interaction between log carat and cut to the spline model. Owner: Đức |
| `models/evaluation_extras.ipynb`, `models/results/extras.json`, `models/tables/`, `models/figures/extras_*` | Tests and checks of the five fitted models that the report needs and no model notebook keeps (it rebuilds M1 to M5 and stops if a coefficient differs from the saved one): overall and nested F tests with HC3 versions, the forward and backward selection of notebook 02 as one table, residual and influence plots of M2 to M5, calibration by predicted price, an independence probe, delta-method intervals for the cut effects of M5 and, on the test part (read once, in the last cells), the coverage of the app's 95% interval and a bootstrap of M5 − M4. Every number goes to `extras.json`, nine LaTeX tables for the report to `models/tables/`, three figures (PNG and PDF) to `models/figures/`. Owner: Quân |
| `app.py` | Streamlit app for price prediction, training-data exploration and model comparison. Owner: Quang |
| `eda/EDA_findings.md`, `eda/MODEL_DECISION.md` | Short summaries with the numbers; read these first |
| `requirements.txt` | Python packages |
| `tools/package_submission.py`, `SUBMISSION_CHECKLIST.md` | Builds and checks the submission archive `Group 13.zip`; the steps before uploading it to Moodle. Script: Quân; checklist: Đức (first version by Quân) |
| `tools/run_all.py` | Reruns everything in a temporary copy (data check, every notebook, the report's tables and numbers, the tests) and compares every number in `models/results/` with the saved files. Owner: Quân |
| `colab/` | Notebook and guides to run `tools/run_all.py --fresh` on Google Colab (`colab/README.md`; Vietnamese guide `colab/HUONG_DAN_COLAB_vi.md`). Owner: Quân |
| `report/` | LaTeX source of the report: `main.tex`, `sections/`, `fit_hcmus.sty`, `references.bib`, `figures/`; `make_figures.py` writes the figures and the tables and numbers in `generated/` from `models/results/`, and `extra/run_all.py` writes the supplementary numbers to `extra/results.json`. Integration: Kiệt. To rebuild: `make_figures.py`, then tectonic or XeLaTeX (see "Report" below) |

The Python files are `common.py`, `app.py`, the tests in `tests/`, the scripts in `tools/`, and the two scripts that rebuild the report's figures and numbers (`report/make_figures.py`, `report/extra/run_all.py`); everything else is a notebook.

## Run it
Python 3.11 or newer is needed (pandas 3 requires it); the pinned versions of `requirements.txt` were tested with Python 3.12.4 (the tests, `tools/run_all.py` and the notebooks).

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
Run these commands from the repository root. To open the notebooks, replace `streamlit run app.py` with `jupyterlab` (the last command above, with the same interpreter path). To run the tests, replace it with `unittest discover -s tests`.

**Using the app.** In *Predict*, select M1–M5 and adjust carat, cut, color or clarity to see the predicted USD price. By default the chart changes carat while holding the three grades fixed. M2 to M5 also show a 95% prediction interval for one stone (residual quantiles in five price bands, the method of notebook 02, section 13); M1 has none because its raw-price prediction can be negative. *Explore* shows observed prices from the training set. *Compare models* switches between the saved test scores and mean 5-fold validation scores. *Sample stone* fills in one of five common stones, and *Varying input* lets the chart vary one grade instead of carat, with the other three inputs held fixed. *Coefficients and tests* lists each model's coefficients (without the 31 spline terms of M4 and M5, which mean nothing one by one), t-tests and fit statistics, plus, for M3 to M5, the price change in percent for each grade level. Below the chart, *Predict* also prices the same stone with all five models, with each model's test MAE, and *What drives this price* shows how much each input moves the price against a reference stone (median carat, lowest grades). *About* sums up the data, the split, the models and their limits.

**Links, measured coverage and warnings.** A link can open *Predict* on a given stone, for example `http://localhost:8501/?model=M2&carat=1.5&cut=Ideal&color=E&clarity=VS1&sweep=color`. The parameters are `model` (M1 to M5), `carat` (a number inside the carat range of the training part), `cut`, `color` and `clarity` (levels spelled as in `common.LEVELS`, `Very+Good` for Very Good) and `sweep` (the varying input: carat, cut, color or clarity); an invalid value is ignored, and the link is read once, when the page opens, and never written back. Next to the 95% interval of M2 to M5 the app shows the measured coverage over all test stones, the share of test stones whose price lies inside their own interval (94.9% for M2 and M4, 94.6% for M3 and M5). When the coverage of the chosen stone's cut, color or clarity level lies more than two binomial standard errors below 95% for the chosen model (2·√(0.95·0.05/n), n being the number of test stones of that level), it adds the share of that level, lowest first, for example `clarity I1 test stones: 55.4%` with M2; *About* names these levels under *Limits*. Both come from `models/results/extras.json` (keys `interval_coverage_test` and `interval_test_part.by_group`), which `models/evaluation_extras.ipynb` writes; without that file neither is shown. A yellow *Extrapolation* warning appears when the chosen weight lies outside the observed carat range of the three grades, when the three grades never occur together in the training part, or when the predicted price or an end of its interval leaves the training prices (326 to 18,823 USD); its last sentence says what the reason means: no training stones there, or no training stone with such a price. For M1 a negative price keeps its own warning, and the reasons become a note. `predict()` refuses a grade level that is not in `common.LEVELS` with a ValueError, instead of giving it a wrong code.

The app loads M3's fitted pipeline. For M1, M2, M4 and M5 it reads the fitted coefficients from the notebooks' result files. It reconstructs the M4/M5 spline basis from training carats and uses the saved Duan factors for the log-price models. It does not refit regression coefficients or score the test set.

**Tests.** `python -m unittest discover tests -v` checks the processed files against a fresh build, the split and the folds, the metrics, the AIC/BIC helper, and the app's predictions and 95% interval against the saved results, plus its links, the measured coverage (over all test stones and by grade level), the extrapolation warning and the input check (59 tests, about 20 to 45 seconds).

**Submission archive.** `python tools/package_submission.py --report <final PDF> --video <demo MP4> --verify` writes `Group 13.zip` at the repository root, with everything the brief asks for under one folder `Group 13/` (the report's LaTeX source in `report/`, next to the PDF given with `--report`; folders whose name starts with "." other than `.streamlit/`, `report/build/` and LaTeX by-products stay out) and a `LINKS.md`, which gives the dataset links, says that the complete source code is in the archive and lists an online copy only when it is given: `--video-url LINK` for the video, and `--code-url LINK` for the code, only if the repository is made public (it is private). Before building it checks the data (`common.check()`), the result files and every notebook (an error output stops it; outputs not saved from one top-to-bottom run give a warning); afterwards it reads every file back from the archive, and `--verify` runs `common.py check` and the tests in an extracted copy. `--draft` writes `Group 13 (draft).zip` without the report and the video, for a trial run. The steps around it are in `SUBMISSION_CHECKLIST.md`. Never commit the archive, the PDF or the video.

**Check everything at once.** `python tools/run_all.py` copies the repository (without the files that `.gitignore` keeps out of git) to a temporary folder and there runs `common.check()`, every notebook top to bottom from empty outputs (in a new kernel of the same interpreter), `report/make_figures.py`, whose tables and numbers in `report/generated/*.tex` must come back equal to the committed files (as text, line endings ignored), and the tests; then it compares every number in `models/results/*.json` with the saved files (relative tolerance 1e-6; package versions and the floating-point agreement checks of `extras.json` are not compared). It changes nothing in the repository (it hashes every file before and after the run to check); the report goes to `run_all_report.md` in the current folder, a name that git ignores. With `--fresh` it first deletes the saved results and model files in the copy, so every number, the test scores included, is recomputed from the data; on a Windows machine a `--fresh` run took about 2 to 6 minutes. It needs nbclient, nbformat and ipykernel, which JupyterLab installs. To run it on Google Colab, see `colab/README.md`.

**Report.** The LaTeX source of the report is in `report/`. `report/extra/run_all.py` computes the supplementary numbers of the evaluation (paired fold differences, the bootstrap on the test part, the interval coverage and others) into `report/extra/results.json`; its bootstrap and coverage are superseded by `models/results/extras.json`, which the report prints. `report/make_figures.py` writes the figures to `report/figures/` and the tables and number macros to `report/generated/` from `models/results/*.json` (`extras.json` included) and `report/extra/results.json`; never edit `generated/` by hand. The tables of `models/evaluation_extras.ipynb` can be included from `report/main.tex` with `\input{../models/tables/<name>}`. To rebuild the PDF, from `report/`: `python make_figures.py` (after `python extra/run_all.py` if the supplementary numbers must be recomputed), then compile `main.tex` with XeLaTeX into `report/build/`, for example `tectonic -X compile --outdir build main.tex` after creating `build/`. The PDF is not committed (`report/build/`, a PDF compiled directly in `report/` and the LaTeX by-products are git-ignored); it goes into the archive with `tools/package_submission.py --report`.

Notebooks import `common.py` from the repository root, so open them from inside the repo (`eda/` or `models/`). To rebuild the processed files: `python common.py`; to check that they match a fresh build: `python common.py check`.

### Saved models and dependencies

Use `joblib.load()` only for trusted group-produced model artifacts.
Joblib uses pickle and can execute code when loading untrusted files.

Use the pinned dependency versions in `requirements.txt`
when training and loading saved models.

M3 reuses recorded test results after checking its fitted
model and CV on documentation-only reruns; it evaluates
test only if no result file exists.

### Reproduce M4

The notebook and the published `models/m4.joblib` use the same environment. With Python 3.12.14, install the pinned packages using `python -m pip install -r requirements.txt`, then start `python -m jupyterlab` from that environment. Open `models/M4_log_carat_spline.ipynb` and choose **Restart Kernel and Run All Cells**.

The pipeline was saved with scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6, pandas 3.1.2 and joblib 1.6.0. The bundle records these in `bundle["versions"]`. In `models/results/m4.json`, `versions` records the environment of the original held-out evaluation. With this JSON present, Run All checks the saved predictions and cross-validation on training data and reuses the recorded test scores. If the binary is missing, the notebook rebuilds it from the training data.

## Rules everyone must follow
1. **One data set for everything.** Take the data from `common.py`: `load_train()` and `load_test()` for modelling. Do not write your own cleaning or split, and never edit the files in `data/processed/`. They hold 53,772 rows (168 of 53,940 are dropped: 146 duplicates, 20 zero-size rows and 3 outliers, with one row counted twice), split 80/20 with seed 20261127. Three notebooks also use `load_raw()`: notebook 01 (with `masks()`) to document the data quality, notebook 02 (with `masks()`) for the check that adds the removed duplicates back, and `models/evaluation_extras.ipynb`, section 7, only to describe the row order of the raw file. If a cleaning rule must change, change it in `common.py`, run `python common.py`, and tell everyone.
2. **The test part is scored once**, at the end, for the final numbers. `load_test()` appears only in the last cell(s) of a notebook, after everything else is fixed (in `models/evaluation_extras.ipynb`: section 8, its last cells). Never use it to choose anything. Cross-validation runs on the training part only.
3. Use `common.folds()` for the 5 folds on the training part (`random_state=0`), so every model sees the same folds. Fit everything that learns from data (encoders, spline knots, smearing factor) inside each training fold.
4. Inputs of all five models: `carat`, `cut`, `color`, `clarity`. See `eda/MODEL_DECISION.md` for what M1–M5 are and why.
5. Everyone must be able to explain the code and text they commit (the lab grades this), so read and run a notebook before building on it.

## Who does what
| Person | Part |
|---|---|
| Dương Anh Kiệt | Cleaning, EDA, M1, main report (Problem, Data, integration) |
| Nguyễn Quang Vinh | Shared module `common.py` (first version written by Kiệt: data, folds, metrics, smearing; Vinh is asked to read it and add the pipeline and CV helpers), M3, Evaluation section |
| Trần Vinh Quang | M4, Streamlit app, Application section |
| Tạ Văn Đức | M5, demo video, `requirements.txt`, packaging checklist, Conclusion, References |
| Lê Đình Minh Quân | Reviewed and extended Kiệt’s first M2 notebook, checked the five models and interpreted the additional diagnostics. Revised the report, added coverage, direct links, extrapolation warnings and input checks to the app, and worked on the reproducibility tools, Colab notebook and first submission checklist. [Details](CONTRIBUTIONS.md#lê-đình-minh-quân-details). |

## Working together (Git)
- `main` is always runnable. Work on a branch named `<name>/<topic>` (e.g. `vinh/common-module`) and open a pull request; one other person looks it over before merging.
- **Notebooks merge badly.** Edit only the notebooks you own; if you must change someone else's, ask first. Before committing, Restart & Run All so the saved outputs match the code.
- Commit small, say what changed in the message, never commit the course material, the lab PDF, or large files.
- Keep a short log of who did what in `CONTRIBUTIONS.md` (the lab needs evidence that everyone took part).
