# Lab 01 – Linear Regression on the diamonds data

Predict the price of a diamond (USD) from `carat`, `cut`, `color`, `clarity` with five linear-regression models (M1–M5). Dataset: `diamonds` (ggplot2 / OpenML 42225), 53,940 rows.

## Where things are
| Path | What |
|---|---|
| `data/raw/diamonds_openml_42225.csv` | Raw data, never edited |
| `eda/01_EDA_diamonds.ipynb` | EDA (training part only). Owner: Kiệt |
| `eda/02_Model_selection.ipynb` | How the five models were chosen (cross-validation on the training part) |
| `models/M1_raw_price_ols.ipynb`, `models/results/m1.json` | M1 (OLS on raw price): fit, diagnostics, CV, test score (scored once), results file for the report. Owner: Kiệt |
| `eda/EDA_findings.md`, `eda/MODEL_DECISION.md` | Short summaries with the numbers; read these first |
| `requirements.txt` | Python packages |

Planned (create when you start your part): `common.py` (shared code, Vinh), the other model notebooks in `models/` (one notebook per model, same layout as M1), `app.py` (Streamlit app, Quang), `report/`.
Only `common.py` and `app.py` are Python files; everything else is a notebook.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                           # open a notebook in eda/ and Run All
```
Notebooks use relative paths (`../data/raw/...`), so open them from inside the repo.

## Rules everyone must follow
1. **One split for everything.** Clean the data as in notebook 01 (drop 146 duplicates, 20 zero-size rows, 3 outliers → 53,772 rows), then split 80/20 with `np.random.RandomState(20261127).permutation`; training = first 80% of that permutation, sorted. Do not use any other seed or split.
2. **The test part is scored once**, at the end, for the final numbers. Never use it to choose anything. Cross-validation (5 folds, `random_state=0`) runs on the training part only.
3. Fit everything that learns from data (encoders, spline knots, smearing factor) inside each training fold.
4. Inputs of all five models: `carat`, `cut`, `color`, `clarity`. See `eda/MODEL_DECISION.md` for what M1–M5 are and why.
5. Everyone must be able to explain the code and text they commit (the lab grades this), so read and run a notebook before building on it.

## Who does what
| Person | Part |
|---|---|
| Dương Anh Kiệt | Cleaning, EDA, M1, main report (Problem, Data, integration) |
| Nguyễn Quang Vinh | Shared module `common.py` (split, pipeline, metrics, smearing), M3, Evaluation section |
| Trần Vinh Quang | M4, Streamlit app, Application section |
| Tạ Văn Đức | M5, demo video, `requirements.txt`, packaging checklist, Conclusion, References |
| Lê Đình Minh Quân | M2, final read-through of the report |

## Working together (Git)
- `main` is always runnable. Work on a branch named `<name>/<topic>` (e.g. `vinh/common-module`) and open a pull request; one other person looks it over before merging.
- **Notebooks merge badly.** Edit only the notebooks you own; if you must change someone else's, ask first. Before committing, Restart & Run All so the saved outputs match the code.
- Commit small, say what changed in the message, never commit the course material, the lab PDF, or large files.
- Keep a short log of who did what in `CONTRIBUTIONS.md` (the lab needs evidence that everyone took part).
