# Contribution log

Work is split as in the "Who does what" table of `README.md`. The files of each part are the ones listed there. AI tools used in this work are declared in section 7 of the report.

| Name | Part | Files and deliverables |
| ---- | ---- | ---------------------- |
| Dương Anh Kiệt | Cleaning, EDA, M1, main report (Problem, Data, integration) | `eda/01_EDA_diamonds.ipynb`, `eda/02_Model_selection.ipynb`, `eda/EDA_findings.md`, `eda/MODEL_DECISION.md`, first version of `common.py` and the processed train and test files, `models/M1_raw_price_ols.ipynb`, `models/results/m1.json`. Report sections Problem and Data, and the integration of the whole report. Final integration pass on the repository: `tests/`, AIC and BIC of M1 to M5 on one scale (`common.py`, `eda/MODEL_DECISION.md`), English M4 notebook and app, 95% prediction interval and added features in `app.py`, README. |
| Nguyễn Quang Vinh | Shared module `common.py`, M3, Evaluation section | Pipeline and cross-validation helpers in `common.py`, `models/M3_log_price_dummy_ols.ipynb`, `models/results/m3.json`, `models/results/m3.joblib`. Evaluation section of the report. |
| Trần Vinh Quang | M4, Streamlit app, Application section | `models/M4_log_carat_spline.ipynb`, `models/results/m4.json`, `models/m4.joblib`, `app.py` with `assets/` and `.streamlit/`. Application section of the report. |
| Tạ Văn Đức | M5, demo video, `requirements.txt`, packaging checklist, Conclusion, References | `models/M5_spline_cut_ols.ipynb`, `models/results/m5.json`, `requirements.txt`, the demo video and the packaging checklist. Conclusion and References sections of the report. |
| Lê Đình Minh Quân | M2 (review and extension of Kiệt's first version); further tests and diagnostics (`models/evaluation_extras.ipynb`); the app's measured coverage, links, extended extrapolation warning and input check; final read-through and revision of the report; reproducibility and submission tools | `models/M2_log_price_ols.ipynb`, `models/results/m2.json`, `models/evaluation_extras.ipynb`, `models/results/extras.json`, the nine tables in `models/tables/`, the figures `models/figures/extras_*`, his parts of `app.py` and `tests/test_app.py` (25 tests), `tools/run_all.py`, `tools/package_submission.py`, `colab/`, the first `SUBMISSION_CHECKLIST.md`, and the revision of `report/`. Details in the next section. |

## Lê Đình Minh Quân: details

Pull request #13 (branch `quan/final-read-through`, 9 and 10 December 2026, 66 files changed). The 66 files include the LaTeX source of the report as Kiệt sent it on 9 December 2026, committed unchanged in `a719137` and called "the draft" below. Kiệt wrote the first M2 notebook. Quân reviewed and extended it, checked the five models against their saved results, and interpreted the additional diagnostics for the report. The entries below distinguish those changes from results already present in the model notebooks.

### Model M2 (`models/M2_log_price_ols.ipynb`, `models/results/m2.json`)

- Corrected the 95% prediction interval of the example stone (1 carat, Ideal, G, VS2), computed with the t distribution on the log scale. Its two ends had been multiplied by Duan's smearing factor, which gives the mean price, not the price of one stone. The interval is now 3,781–6,718 USD instead of 3,822–6,790; every other saved number of M2 differs by less than 1e-9 in relative terms.
- Added HC3 confidence intervals (MacKinnon and White 1985), and an influence check (leverage, studentized residuals, Cook's distance) with a refit without the rows above the 4/n cut-off, to see how far the elasticity and the grade steps move.
- Added calibration by decile of the *predicted* price (out of fold), and a simulation in which M2 is exactly right: grouped by the actual price it still shows the pattern of notebook 02 (too high for the cheapest stones, too low for the dearest); grouped by the prediction it does not.
- The paths of `m1.json` and `m2.json` now start from the repository root instead of the working folder, and the owner line says who wrote the first version.

### Further tests and diagnostics (`models/evaluation_extras.ipynb`, `models/results/extras.json`, `models/tables/`, `models/figures/extras_*`)

- The notebook first rebuilds M1–M5 and stops unless every coefficient matches the saved results (largest difference 4.9e-10).
- Two tables, each test with its HC3 Wald version: the overall F test of the five models (H0: every slope is 0) and the nested F tests M2 ⊂ M3 ⊂ M4 ⊂ M5. New are the M2 ⊂ M3 test and the HC3 Wald tests other than that of M4 ⊂ M5; the other F tests were saved by the model notebooks and are checked against them.
- The forward and backward block selection of notebook 02 (section 11) as one table, with the partial F test of each step.
- One residual figure and the influence of single rows for M2–M5, with a refit without the rows with D > 4/n. Each model notebook already had its own residual plots, and notebook 02 the influence measures of M5.
- Independence: cluster-robust standard errors (CR1; a cluster is the stones with the same four inputs) for M3 and M5, against the HC3 ones. The raw file is made of 164 runs, each sorted by price, so a Durbin–Watson test on row order measures that sorting, not independence, and is not used as a test.
- Calibration by decile of the predicted price for M2–M5, with a simulation of an exactly right model.
- HC3 delta-method intervals for the cut effects of M5: the draft had computed them with `report/extra/run_all.py`. The notebook recomputes them, checks the draft's statements, adds the gap in percentage points and exports the table at 0.3, 0.5, 0.7, 1.0 and 1.5 carat.
- On the test part, in the last cells only:
  - the coverage of the app's 95% interval by cut, color, clarity and carat group, which shows where the interval is too narrow (clarity I1 and cut Fair);
  - a recomputation of the overall coverage and the coverage by the app's five prediction bands, with the app's own functions, and of the bootstrap of M5 − M4 (seed 20261209, RMSE of log price added). The draft had computed both with `report/extra/run_all.py` (bootstrap seed 20261127).
- Nine LaTeX tables with Vietnamese captions, all in Appendix A of the report, and three figures (the report uses the residual figure).

### Application (`app.py`, `tests/test_app.py`)

- Next to the 95% interval, the coverage measured on the test part: over all test stones and, when a grade level of the stone is under-covered (more than two binomial standard errors below 95%), that level's coverage too (e.g. clarity I1 with M5: 76.4%). One item added under About → Limits names those levels.
- Links that open the app on a given stone and model, e.g. `?model=M2&carat=1.5&cut=Ideal&color=E&clarity=VS1&sweep=color`.
- An extrapolation warning that gives its reasons. The app already had two notes (a carat outside the range seen for that combination of grades; a combination absent from the training part); they became one warning, which also prints that carat range. New reason: a predicted price or an interval end outside the training prices (326 to 18,823 USD).
- An input check: `predict()` raises an error for an unknown grade level. Before, such a level silently became code −1 in M1 and M2, or the base level in M4 and M5.
- 25 new tests: the suite grew from 34 to 59 tests, all passing.

### Reproducibility and submission (`tools/`, `colab/`, `SUBMISSION_CHECKLIST.md`)

- `tools/run_all.py`: one command that, in a throwaway copy of the repository, checks the data, reruns the 8 notebooks from the start, runs `report/make_figures.py` and compares the files it writes (`report/generated/`) with the repository's, runs the tests, and compares the numbers in `models/results/*.json` with the files in the repository. With `--fresh` it first deletes the saved results and model files in the copy, so that every number is recomputed; the `--fresh` run before opening pull request #13 passed (4,653 numbers, largest relative difference 9e-11).
- `tools/package_submission.py`: builds `Group 13.zip` (data, code, notebooks, tests, report PDF and source, demo video, `LINKS.md`), checks every file against its source, and with `--verify` reruns the data check and the tests from the extracted archive.
- The first version of `SUBMISSION_CHECKLIST.md`, for Đức's packaging checklist.
- `colab/`: a Colab notebook and guides in English and Vietnamese to run `tools/run_all.py --fresh` on Google Colab (the notebook was run on a personal machine; nobody has tried it on Colab yet).
- README sections for all of the above, the calibration wording of `eda/MODEL_DECISION.md` and `eda/EDA_findings.md`, and `.gitignore` entries for build outputs.

### Report (`report/`)

- Final read-through of the whole report, making the lecturer's order explicit: selection, fit, t, F and residual tests, then interpretation (M2 now checks its residuals before interpreting, as M1 already did).
- Section 5.1 renamed "So sánh năm mô hình theo từng tiêu chí"; the draft's sentence "M5 đứng đầu" now says that M5 has a lower MAPE and RMSE of log price than the other models.
- The further tests and diagnostics above added to the report (sections 3 and 4, Appendix A). Of the F tests, the draft had printed the overall F of M1, the F of M3 ⊂ M4 and of M4 ⊂ M5, and the HC3 Wald test of M4 ⊂ M5.
- Two errors of the draft corrected: "every p is below 10⁻¹⁶, so a correction for multiple tests changes no conclusion" (the Premium interaction of M5 has p ≈ 0.03), and a relative price gap (−0.35%) printed as percentage points (in points it is −0.40).
- Six references added (9 → 15), the application section and its screenshot brought up to date, and the group number on the cover.
- The main text (sections 1–7) went from 27 pages to 20: the text was tightened and the detail tables and figures moved to Appendix A; the table of contents fits on one page instead of two; Appendix B (work split) is new.
- `report/make_figures.py` also reads `models/results/extras.json` and has 50 asserts instead of 22, which stop the build if a checked number or claim no longer holds; PNG figures are rewritten only when their pixels change.
- `report/make_figures.py` runs on Windows (UTF-8 console output, LF line endings); `report/extra/run_all.py` finds the repository root instead of using a fixed Linux path, reads and writes UTF-8 with LF line endings, and finds notebook cells by their content.
