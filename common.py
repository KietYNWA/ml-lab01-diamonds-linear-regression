"""Shared code for Lab 01: data, folds, metrics, smearing and shared model pipelines.

Notebooks and scripts take their data from here, so the cleaning rules and the split are
defined in one place.

    from common import load_train, load_test, LEVELS, folds, metrics, smearing_factor
    from common import (make_linear_pipeline, fit_pipeline, predict_usd,
                        score_pipeline, cross_validate_pipeline)
    from common import aic_bic, price_scale_criteria     # AIC and BIC of M1 to M5 on one scale

The pipeline helpers support custom sklearn pipelines (including spline preprocessing).
M1/M2 retain their original notebooks; raw-carat/raw-target options are retained
for compatibility and future raw-price baselines, not required by M3.

Command line (run from anywhere):
    python common.py          rebuild data/processed/ from data/raw/ and write the two files
    python common.py check    rebuild in memory and compare with the files on disk (writes nothing)

Rules (see README.md):
    * Do not write your own cleaning or split in a notebook. Use load_train() and load_test().
      (load_raw() and masks() exist only to document the data quality and to check the removed rows.)
    * load_test() appears only in the last cell of a notebook, after everything else is fixed.
    * Use folds() for cross-validation, so every model sees the same folds.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "diamonds_openml_42225.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "diamonds_train.csv"
TEST_CSV = ROOT / "data" / "processed" / "diamonds_test.csv"

SPLIT_SEED = 20261127      # one split for the whole project
FOLD_SEED = 0              # cross-validation folds on the training part
N_FOLDS = 5

# Row counts, checked every time the data is rebuilt.
N_RAW, N_CLEAN, N_TRAIN, N_TEST = 53940, 53772, 43017, 10755

# Levels of the three ordered grades, worst to best. The integer codes 0, 1, 2... follow this order.
LEVELS = {
    "cut":     ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color":   ["J", "I", "H", "G", "F", "E", "D"],
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}


# ----------------------------------------------------------------------------- data
def load_raw():
    """The raw file, exactly as downloaded."""
    return pd.read_csv(RAW_CSV)


def masks(raw):
    """Boolean masks of the three kinds of rows that are removed: duplicates, zero-size rows, oversized rows."""
    dup = raw.duplicated()                                    # repeats an earlier row exactly
    zero = (raw[["x", "y", "z"]] == 0).any(axis=1)            # x, y or z equal to 0
    big = (raw.y > 20) | (raw.z > 20)                         # dimension far above the largest x
    return dup, zero, big


def clean(raw):
    """The raw rows that stay after removing duplicates, zero-size rows and oversized rows."""
    dup, zero, big = masks(raw)
    return raw[~(dup | zero | big)].reset_index(drop=True)


def split(df):
    """Split the cleaned rows 80/20: the first 80% of one seeded permutation (sorted) is the training part."""
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(df))
    n_train = int(0.8 * len(df))
    return (df.iloc[np.sort(perm[:n_train])].reset_index(drop=True),
            df.iloc[np.sort(perm[n_train:])].reset_index(drop=True))


def build():
    """Raw file to (train, test), with checks. Nothing is written."""
    raw = load_raw()
    df = clean(raw)
    train, test = split(df)
    assert (len(raw), len(df), len(train), len(test)) == (N_RAW, N_CLEAN, N_TRAIN, N_TEST), "row counts changed"
    assert round(train.price.mean()) == 3914 and round(test.price.mean()) == 4001, "split changed"
    return train, test


def prepare():
    """Write data/processed/diamonds_train.csv and diamonds_test.csv from the raw file."""
    train, test = build()
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False, lineterminator="\n")      # same bytes on Windows and Linux
    test.to_csv(TEST_CSV, index=False, lineterminator="\n")
    return train, test


def check():
    """Rebuild in memory and require the files on disk to be identical.

    Raises AssertionError if they differ, and FileNotFoundError if data/processed/ has not been made yet.
    """
    train, test = build()
    pd.testing.assert_frame_equal(train, load_train(), check_exact=True)
    pd.testing.assert_frame_equal(test, load_test(), check_exact=True)


def load_train():
    """The training part (43,017 rows)."""
    return pd.read_csv(TRAIN_CSV)


def load_test():
    """The test part (10,755 rows). Call it only in the last cell of a notebook."""
    return pd.read_csv(TEST_CSV)


def folds():
    """The shared 5 folds as (train_index, validation_index) pairs of positions in the training part."""
    return list(KFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED).split(np.arange(N_TRAIN)))


# ----------------------------------------------------------------------------- metrics
def metrics(y, p):
    """MAE and RMSE in the unit of y, R2 (no unit) and MAPE (percent). y and p are in dollars."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return dict(MAE=np.mean(np.abs(y - p)), RMSE=np.sqrt(np.mean((y - p) ** 2)),
                R2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), MAPE=np.mean(np.abs(y - p) / y) * 100)


def smearing_factor(residuals):
    """Duan (1983) factor that turns exp(prediction of log price) into a prediction of price.

    residuals are y_log - fitted_log on the training rows of ONE fold, so compute it inside each fold.
    """
    return float(np.mean(np.exp(np.asarray(residuals, dtype=float))))


# ----------------------------------------------------------------------------- shared model helpers
# Pipelines receive the original feature columns, not a pre-fitted design matrix.
FEATURES = ["carat", "cut", "color", "clarity"]


def make_linear_pipeline(grade_encoding="dummy", log_carat=True):
    """Build M3 or an ordinal M2-equivalent CV baseline; fit centering within each fold.

    log_carat=False is retained for raw-carat baselines and API compatibility.
    The original M1/M2 notebooks do not call this helper.
    """
    categories = list(LEVELS.values())
    if grade_encoding == "dummy":
        grade = OneHotEncoder(categories=categories, drop="first", sparse_output=False)
    elif grade_encoding == "ordinal":
        grade = OrdinalEncoder(categories=categories)
    else:
        raise ValueError("grade_encoding must be dummy or ordinal")
    carat = Pipeline([("log", FunctionTransformer(np.log)),
                      ("center", StandardScaler(with_std=False))]) if log_carat else "passthrough"
    prep = ColumnTransformer([("carat", carat, ["carat"]),
                              ("grade", grade, list(LEVELS))])
    return Pipeline([("prep", prep), ("ols", LinearRegression())])


def fit_pipeline(pipeline, frame, log_target=True):
    """Fit a fresh clone with training-only preprocessing and smearing.

    log_target=False is retained for raw-price baselines and API compatibility;
    it is not used by M3 and sets the smearing factor to 1.
    """
    x = frame[FEATURES]
    y = frame.price.to_numpy(dtype=float)
    target = np.log(y) if log_target else y
    fitted = clone(pipeline).fit(x, target)
    factor = smearing_factor(target - fitted.predict(x)) if log_target else 1.0
    return {"pipeline": fitted, "log_target": log_target, "smearing": factor}


def predict_usd(model, frame):
    """Predict USD from raw feature columns, using a fitted model bundle."""
    p = model["pipeline"].predict(frame[FEATURES])
    return np.exp(p) * model["smearing"] if model["log_target"] else p


def score_pipeline(model, frame):
    """Dollar metrics, plus log-scale metrics only for log-target models."""
    y = frame.price.to_numpy(dtype=float)
    out = metrics(y, predict_usd(model, frame))
    if model["log_target"]:
        m = metrics(np.log(y), model["pipeline"].predict(frame[FEATURES]))
        out.update(RMSE_log=m["RMSE"], R2_log=m["R2"])
    return {k: float(v) for k, v in out.items()}


def cross_validate_pipeline(pipeline, train, log_target=True):
    """Shared 5-fold CV; fit every transform/model/smearing factor inside each fold."""
    assert len(train) == N_TRAIN
    rows = []
    oof_usd = np.empty(len(train))
    oof_raw = np.empty(len(train))
    for tr, va in folds():
        model = fit_pipeline(pipeline, train.iloc[tr], log_target)
        valid = train.iloc[va]
        rows.append(score_pipeline(model, valid))
        oof_usd[va] = predict_usd(model, valid)
        p = model["pipeline"].predict(valid[FEATURES])
        oof_raw[va] = np.exp(p) if log_target else p
    scores = pd.DataFrame(rows)
    summary = pd.DataFrame({"mean": scores.mean(), "std_error": scores.std(ddof=1) / np.sqrt(len(scores))})
    return scores, summary, oof_usd, oof_raw


# ----------------------------------------------------------------------------- information criteria
def aic_bic(rss, k, n, log_price_sum=0.0):
    """AIC and BIC as n*log(RSS) + 2k and n*log(RSS) + k*log(n), the convention of the model notebooks.

    Values are only comparable between models with the same response. To put a log-price model
    on the price scale, pass log_price_sum = sum(log(price)) over the same rows: the change of
    variable from log(price) to price adds 2*sum(log(price)) to -2*log-likelihood.
    """
    base = n * np.log(rss)
    return base + 2 * k + 2 * log_price_sum, base + k * np.log(n) + 2 * log_price_sum


def price_scale_criteria():
    """AIC and BIC of M1 to M5 on the price scale, read from models/results/. Lower is better.

    M1 models price, the others model log price. Every number is computed on the training part with
    Gaussian errors, so M1 is only a rough benchmark (its residual variance grows with price).
    """
    results = {m: json.loads((ROOT / "models" / "results" / f"{m.lower()}.json").read_text(encoding="utf-8"))
               for m in ("M1", "M2", "M3", "M4", "M5")}
    prices = load_train()["price"].to_numpy(dtype=float)
    n, log_sum = len(prices), float(np.log(prices).sum())
    rows = {}
    for name, r in results.items():
        if "information_criteria" in r:
            ic = r["information_criteria"]
            rss, k = ic.get("RSS_usd2", ic.get("RSS_log")), ic["n_params"]
        else:                                           # M4 stores sigma and the residual degrees of freedom
            k = n - r["fit"]["df_resid"]
            rss = r["fit"]["sigma"] ** 2 * r["fit"]["df_resid"]
        aic, bic = aic_bic(rss, k, n, 0.0 if name == "M1" else log_sum)
        rows[name] = {"k": int(k), "AIC": aic, "BIC": bic}
    table = pd.DataFrame(rows).T
    table["k"] = table["k"].astype(int)
    table["dAIC"], table["dBIC"] = table["AIC"] - table["AIC"].min(), table["BIC"] - table["BIC"].min()
    return table


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
        print("OK: data/processed/ matches a fresh build from data/raw/")
    elif len(sys.argv) == 1:
        tr, te = prepare()
        print(f"wrote {TRAIN_CSV.relative_to(ROOT)} ({len(tr)} rows) and {TEST_CSV.relative_to(ROOT)} ({len(te)} rows)")
    else:
        sys.exit(__doc__)
