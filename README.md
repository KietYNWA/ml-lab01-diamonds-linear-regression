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
| `models/M3_log_price_dummy_ols.ipynb`, `models/results/m3.json`, `models/results/m3.joblib` | M3: log-log OLS with dummy grades, diagnostics, CV, recorded test results, saved model. |
| `eda/EDA_findings.md`, `eda/MODEL_DECISION.md` | Short summaries with the numbers; read these first |
| `requirements.txt` | Python packages |

Planned (create when you start your part): the notebooks of M4 and M5 in `models/` (one notebook per model, same layout as M1), `app.py` (Streamlit app, Quang).
Only `common.py` and `app.py` are Python files; everything else is a notebook.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                           # open a notebook in eda/ and Run All
```
Notebooks import `common.py` from the repository root, so open them from inside the repo (`eda/` or `models/`). To rebuild the processed files: `python common.py`; to check that they match a fresh build: `python common.py check`.

### Saved models and dependencies

Use `joblib.load()` only for trusted group-produced model artifacts.
Joblib uses pickle and can execute code when loading untrusted files.

Use the pinned dependency versions in `requirements.txt`
when training and loading saved models.

M3 reuses recorded test results after checking its fitted
model and CV on documentation-only reruns; it evaluates
test only if no result file exists.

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
