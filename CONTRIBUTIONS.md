# Contribution log

Work is split as in the "Who does what" table of `README.md`. The files of each part are the ones listed there.

| Name | Part | Files and deliverables |
| ---- | ---- | ---------------------- |
| Dương Anh Kiệt | Cleaning, EDA, M1, main report (Problem, Data, integration) | `eda/01_EDA_diamonds.ipynb`, `eda/02_Model_selection.ipynb`, `eda/EDA_findings.md`, `eda/MODEL_DECISION.md`, first version of `common.py` and the processed train and test files, `models/M1_raw_price_ols.ipynb`, `models/results/m1.json`. Report sections Problem and Data, and the integration of the whole report. Final integration pass on the repository: `tests/`, AIC and BIC of M1 to M5 on one scale (`common.py`, `eda/MODEL_DECISION.md`), English M4 notebook and app, 95% prediction interval and three added features in `app.py`, README. |
| Nguyễn Quang Vinh | Shared module `common.py`, M3, Evaluation section | Pipeline and cross-validation helpers in `common.py`, `models/M3_log_price_dummy_ols.ipynb`, `models/results/m3.json`, `models/results/m3.joblib`. Evaluation section of the report. |
| Trần Vinh Quang | M4, Streamlit app, Application section | `models/M4_log_carat_spline.ipynb`, `models/results/m4.json`, `models/m4.joblib`, `app.py` with `assets/` and `.streamlit/`. Application section of the report. |
| Tạ Văn Đức | M5, demo video, `requirements.txt`, packaging checklist, Conclusion, References | `models/M5_spline_cut_ols.ipynb`, `models/results/m5.json`, `requirements.txt`, the demo video and the packaging checklist. Conclusion and References sections of the report. |
| Lê Đình Minh Quân | M2, final read-through of the report | `models/M2_log_price_ols.ipynb`, `models/results/m2.json`. Final read-through of the report. |
