# Lab 01 – Linear Regression on the diamonds data

Predict the price of a diamond (USD) from `carat`, `cut`, `color`, `clarity` with five linear-regression models (M1–M5). Dataset: `diamonds` (ggplot2 / OpenML 42225), 53,940 rows.

## Where things are
| Path | What |
|---|---|
| `data/raw/diamonds_openml_42225.csv` | Raw data, never edited |
| `data/processed/diamonds_train.csv`, `diamonds_test.csv` | The cleaned data, already split 80/20 (43,017 and 10,755 rows). Made by `python common.py`, never edited by hand |
| `common.py` | Shared code: loads the train and test files, the folds, the metrics, the Duan factor, pipeline/CV helpers |
| `eda/01_EDA_diamonds.ipynb` | EDA (training part only). Owner: Kiệt |
| `eda/02_Model_selection.ipynb` | How the five models were chosen (cross-validation on the training part) |
| `models/M1_raw_price_ols.ipynb`, `models/results/m1.json` | M1 (OLS on raw price): fit, diagnostics, CV, test score (scored once), results file for the report. Owner: Kiệt |
| `models/M2_log_price_ols.ipynb`, `models/results/m2.json` | M2 (OLS on log price, log carat, integer grades, Duan smearing): same sections as M1, plus the book's three variance tests, AIC/BIC and an interval example. Owner: Quân |
| `models/M3_log_price_dummy_ols.ipynb`, `models/results/m3.json`, `models/results/m3.joblib` | M3: log-log OLS with dummy grades, diagnostics, CV, recorded test results, saved model. Owner: Vinh |
| `models/M4_log_carat_spline.ipynb`, `models/results/m4.json`, `models/m4.joblib` | M4: log-price OLS with a 30-knot cubic spline in log carat and grade dummies. The notebook includes coefficient inference, diagnostics, a what-if curve, 5-fold CV and the saved test results. Owner: Quang |
| `models/M5_spline_cut_ols.ipynb`, `models/results/m5.json` | M5 adds an interaction between log carat and cut to the spline model. Owner: Đức |
| `app.py` | Streamlit app for price prediction, training-data exploration and model comparison. Owner: Quang |
| `eda/EDA_findings.md`, `eda/MODEL_DECISION.md` | Short summaries with the numbers; read these first |
| `requirements.txt` | Python packages |

Only `common.py`, `app.py` and the two files in `tests/` are Python files; everything else is a notebook.

## Run it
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

The app loads M3's fitted pipeline. For M1, M2, M4 and M5 it reads the fitted coefficients from the notebooks' result files. It reconstructs the M4/M5 spline basis from training carats and uses the saved Duan factors for the log-price models. It does not refit regression coefficients or score the test set.

**Tests.** `python -m unittest discover tests -v` checks the processed files against a fresh build, the split and the folds, the metrics, the AIC/BIC helper, and the app's predictions and 95% interval against the saved results (34 tests, about 15 seconds).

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
1. **One data set for everything.** Take the data from `common.py`: `load_train()` and `load_test()` for modelling. Do not write your own cleaning or split, and never edit the files in `data/processed/`. They hold 53,772 rows (168 of 53,940 are dropped: 146 duplicates, 20 zero-size rows and 3 outliers, with one row counted twice), split 80/20 with seed 20261127. Two notebooks also use `load_raw()` and `masks()`: notebook 01 to document the data quality, and notebook 02 for the check that adds the removed duplicates back. If a cleaning rule must change, change it in `common.py`, run `python common.py`, and tell everyone.
2. **The test part is scored once**, at the end, for the final numbers. `load_test()` appears only in the last cell of a notebook, after everything else is fixed. Never use it to choose anything. Cross-validation runs on the training part only.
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
| Lê Đình Minh Quân | M2, final read-through of the report |

## Working together (Git)
- `main` is always runnable. Work on a branch named `<name>/<topic>` (e.g. `vinh/common-module`) and open a pull request; one other person looks it over before merging.
- **Notebooks merge badly.** Edit only the notebooks you own; if you must change someone else's, ask first. Before committing, Restart & Run All so the saved outputs match the code.
- Commit small, say what changed in the message, never commit the course material, the lab PDF, or large files.
- Keep a short log of who did what in `CONTRIBUTIONS.md` (the lab needs evidence that everyone took part).
