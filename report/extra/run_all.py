"""Missing evaluation numbers for Lab1, using the project's own code (cells of the model notebooks + common.py).
Read-only on the repo; writes only next to this file."""
import json, sys, os, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]        # repository root: report/extra/ -> report/ -> root
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
os.environ["MPLBACKEND"] = "Agg"
import common

R = {n: json.loads((REPO / "models/results" / f"{n}.json").read_text(encoding="utf-8")) for n in ("m2", "m3", "m4", "m5")}


def code_cells(nb, *prefixes):
    """Indices of the code cells of models/<nb> whose source starts with each prefix, one cell per prefix.
    Cells are found by their first characters, not by position, because the position of a cell moves when
    cells are added above it (this happened to the M2 notebook). Fails if a prefix matches no cell or more than one."""
    with open(REPO / "models" / nb, encoding="utf-8") as fh:
        cells = json.load(fh)["cells"]
    found = []
    for prefix in prefixes:
        hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith(prefix)]
        if len(hits) != 1:
            raise SystemExit(f"{nb}: {len(hits)} code cells start with {prefix!r}, expected exactly 1")
        found += hits
    return found


def run_cells(nb, idxs, ns):
    with open(REPO / "models" / nb, encoding="utf-8") as fh:
        cells = json.load(fh)["cells"]
    ns.setdefault("display", lambda *a, **k: None)
    for i in idxs:
        src = "".join(cells[i]["source"])
        src = src.replace('next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "common.py").exists())', f'Path({str(REPO)!r})')
        src = src.replace('next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())', f'Path({str(REPO)!r})')
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, f"{nb}:cell{i}", "exec"), ns)
    return ns


# ---------------------------------------------------------------- load project code
M5NB, M4NB, M2NB = "M5_spline_cut_ols.ipynb", "M4_log_carat_spline.ipynb", "M2_log_price_ols.ipynb"
n5 = {"__name__": "m5nb"}                                  # imports, training part, design and fit(), full fit with inference
run_cells(M5NB, code_cells(M5NB, "from pathlib import Path", "train = load_train()", "N_KNOTS = 30", "m5 = fit(train)"), n5)
n5["m1"] = json.loads((REPO / "models/results/m1.json").read_text(encoding="utf-8"))
run_cells(M5NB, code_cells(M5NB, "def m4_fit_predict(tr_df, va_df):"), n5)    # CV of M5 and M4 (asserts the MODEL_DECISION numbers)
n4 = {"__name__": "m4nb"}                                  # imports and full fit, fit_m4, CV (asserts)
run_cells(M4NB, code_cells(M4NB, "from pathlib import Path", "def fit_m4(frame, log_prices):", "fold_rows = []"), n4)
n2 = {"__name__": "m2nb"}                                  # imports, training part, design matrix, OLS fit
run_cells(M2NB, code_cells(M2NB, "from pathlib import Path", "train = load_train()", "def codes(d):", "def ols_fit(X, y):"), n2)
n2["resid"], n2["fitted"], n2["y_usd"] = n2["fit"]["resid"], n2["fit"]["fitted"], n2["y_usd"]
run_cells(M2NB, code_cells(M2NB, "s_train = smearing_factor(resid)"), n2)       # Duan factor of the full fit

train, test = common.load_train(), common.load_test()
ytr, yte = train.price.to_numpy(float), test.price.to_numpy(float)
ltr, lte = np.log(ytr), np.log(yte)

# ---------------------------------------------------------------- 0. verification
ver = {}
def cmp(name, got, ref, tol=5e-5):
    ver[name] = dict(got=float(got), stored=float(ref), absdiff=float(abs(got - ref)))
f5, f4 = n5["f5"], n5["f4"]
for m, fd in (("m5", f5), ("m4_via_M5nb", f4)):
    ref = R["m5"]["cv"] if m == "m5" else R["m4"]["cv"]
    for k in ("RMSE_log", "MAE", "MAPE", "RMSE", "R2"):
        cmp(f"{m}.cv.{k}", fd[k].mean(), ref[k]["mean"])
fs4 = n4["fold_scores"]
for k in ("RMSE_log", "MAE", "MAPE", "RMSE", "R2"):
    cmp(f"m4.cv.{k}", fs4[k].mean(), R["m4"]["cv"][k]["mean"])
# M5 test
m5 = n5["fit"](train)
p5_log_te = n5["predict_log"](m5, test); p5_te = np.exp(p5_log_te) * m5["smearing"]
t5 = common.metrics(yte, p5_te)
for k in ("MAE", "RMSE", "R2", "MAPE"):
    cmp(f"m5.test.{k}", t5[k], R["m5"]["test"][k])
# M4 test
mod4, s4 = n4["model"], n4["smear"]
inputs = n4["inputs"]
p4_log_te = mod4.predict(test[inputs]); p4_te = np.exp(p4_log_te) * s4
t4 = common.metrics(yte, p4_te)
for k in ("MAE", "RMSE", "R2", "MAPE"):
    cmp(f"m4.test.{k}", t4[k], R["m4"]["test"][k])
cmp("m4.smearing", s4, R["m4"]["smearing_factor"], 1e-9)
cmp("m5.smearing", m5["smearing"], R["m5"]["smearing"], 1e-9)
ver["max_absdiff"] = max(v["absdiff"] for v in ver.values() if isinstance(v, dict))

# ---------------------------------------------------------------- models: fitted log on train/test, smearing
mods = {}
# M2
b2 = n2["fit"]["beta"]
mods["M2"] = dict(fit_tr=n2["fit"]["fitted"], fit_te=np.column_stack([np.ones(len(test)), n2["encode"](test)]) @ b2, s=n2["s_train"])
# M3
m3 = common.fit_pipeline(common.make_linear_pipeline("dummy"), train)
mods["M3"] = dict(fit_tr=m3["pipeline"].predict(train[common.FEATURES]), fit_te=m3["pipeline"].predict(test[common.FEATURES]), s=m3["smearing"])
# M4
mods["M4"] = dict(fit_tr=n4["fitted_log"], fit_te=p4_log_te, s=s4)
# M5
Z5 = np.column_stack([np.ones(len(train)), n5["design"](train, m5["lc_mean"], m5["spline"])])
mods["M5"] = dict(fit_tr=Z5 @ m5["beta"], fit_te=p5_log_te, s=m5["smearing"])
for k, v in mods.items():
    v["pu_tr"], v["pu_te"] = np.exp(v["fit_tr"]) * v["s"], np.exp(v["fit_te"]) * v["s"]
    v["res_tr"], v["res_te"] = ltr - v["fit_tr"], lte - v["fit_te"]
cmp("m2.smearing", mods["M2"]["s"], R["m2"]["smearing"]["duan"], 1e-9)
cmp("m3.smearing", mods["M3"]["s"], R["m3"]["smearing"]["duan"], 1e-9)
for k, nm in (("M2", "m2"), ("M3", "m3")):
    ref = R[nm]["test"]; t = common.metrics(yte, mods[k]["pu_te"])
    for kk in ("MAE", "RMSE", "R2", "MAPE"):
        cmp(f"{nm}.test.{kk}", t[kk], ref[kk])
ver["max_absdiff"] = max(v["absdiff"] for v in ver.values() if isinstance(v, dict))

# ---------------------------------------------------------------- 1. per fold
fold3, _, _, _ = common.cross_validate_pipeline(common.make_linear_pipeline("dummy"), train)
cmp("m3.cv.MAE", fold3["MAE"].mean(), R["m3"]["cv"]["MAE"]["mean"]); cmp("m3.cv.RMSE_log", fold3["RMSE_log"].mean(), R["m3"]["cv"]["RMSE_log"]["mean"])
ver["max_absdiff"] = max(v["absdiff"] for v in ver.values() if isinstance(v, dict))
cols = {"MAE_USD": "MAE", "RMSE_USD": "RMSE", "MAPE_%": "MAPE", "RMSE_log": "RMSE_log"}
fold = {"M3": fold3, "M4": fs4.reset_index(drop=True), "M5": f5}
perfold = {m: {c: [float(x) for x in fold[m][s]] for c, s in cols.items()} for m in fold}
unpaired = {m: {c: dict(mean=float(np.mean(perfold[m][c])), se=float(np.std(perfold[m][c], ddof=1) / np.sqrt(5))) for c in cols} for m in fold}
def paired(a, b):  # a minus b
    out = {}
    for c in cols:
        d = np.array(perfold[a][c]) - np.array(perfold[b][c])
        out[c] = dict(mean_diff=float(d.mean()), paired_se=float(d.std(ddof=1) / np.sqrt(5)), diffs=[float(x) for x in d],
                      folds_first_better=int((d < 0).sum()), folds_first_worse=int((d > 0).sum()))
    return out
pdiff = {"M5-M4": paired("M5", "M4"), "M4-M3": paired("M4", "M3")}

# ---------------------------------------------------------------- 2. paired bootstrap on test
def mets(y, p):
    e = y - p
    return np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e) / y) * 100
rng = np.random.RandomState(20261127)
B = 2000
n = len(yte)
bs = np.empty((B, 3))
for b in range(B):
    i = rng.randint(0, n, n)
    a5, a4 = mets(yte[i], p5_te[i]), mets(yte[i], p4_te[i])
    bs[b] = np.array(a5) - np.array(a4)
pt = np.array(mets(yte, p5_te)) - np.array(mets(yte, p4_te))
boot = {}
for j, nm in enumerate(["MAE_USD", "RMSE_USD", "MAPE_%"]):
    lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
    boot[nm] = dict(point_M5_minus_M4=float(pt[j]), ci95=[float(lo), float(hi)], share_resamples_M5_better=float((bs[:, j] < 0).mean()))

# ---------------------------------------------------------------- 3. intervals (the app's method: five bands of predicted value)
def bands(pred_log_usd, resid):
    edges = np.quantile(pred_log_usd, np.linspace(0, 1, 6))[1:-1]
    band = np.digitize(pred_log_usd, edges)
    return edges, np.array([np.quantile(resid[band == k], [0.025, 0.975]) for k in range(5)])
cover = {}
for k, v in mods.items():
    pl_tr = np.log(v["pu_tr"]); edges, q = bands(pl_tr, ltr - pl_tr)
    price = v["pu_te"]; band = np.digitize(np.log(price), edges)
    lo, hi = price * np.exp(q[band, 0]), price * np.exp(q[band, 1])
    inside = (yte >= lo) & (yte <= hi)
    v["lo"], v["hi"] = lo, hi
    d = dict(overall=dict(coverage=float(inside.mean()), mean_width_usd=float((hi - lo).mean()),
                          below=float((yte < lo).mean()), above=float((yte > hi).mean())),
             edges_log=[float(x) for x in edges], quantiles=q.tolist(), bands=[])
    for b in range(5):
        m = band == b
        d["bands"].append(dict(band=b + 1, n_test=int(m.sum()), coverage=float(inside[m].mean()), mean_width_usd=float((hi - lo)[m].mean()),
                               below=float((yte[m] < lo[m]).mean()), above=float((yte[m] > hi[m]).mean())))
    cover[k] = d
# cross-check M5 against the notebook's own predict_interval and m5.json
nlo, nhi = n5["predict_interval"](m5, test)
cover["M5"]["check"] = dict(notebook_coverage=float(((yte >= nlo) & (yte <= nhi)).mean()), stored_m5_json=R["m5"]["test"]["interval95_coverage"],
                            max_abs_diff_lower_usd=float(np.abs(nlo - mods["M5"]["lo"]).max()), max_abs_diff_upper_usd=float(np.abs(nhi - mods["M5"]["hi"]).max()))

# ---------------------------------------------------------------- 4. M4 residual normality
r4 = mods["M4"]["res_tr"]
jb, jbp = stats.jarque_bera(r4)
jb4 = dict(jarque_bera=float(jb), p_value=float(jbp), skewness=float(stats.skew(r4)), excess_kurtosis=float(stats.kurtosis(r4)),
           stored_skew=R["m4"]["diagnostics"]["skewness"], stored_excess_kurtosis=R["m4"]["diagnostics"]["excess_kurtosis"], n=len(r4))

# ---------------------------------------------------------------- 5. tails of fitted value
tails = {}
for k, v in mods.items():
    t = {}
    for part, fit_, res, pu in (("test", v["fit_te"], v["res_te"], v["pu_te"]), ("train", v["fit_tr"], v["res_tr"], v["pu_tr"])):
        lo_, hi_ = fit_ < 6.0, fit_ > 9.8
        raw = np.exp(fit_)
        t[part] = {"fitted_log_below_6.0": dict(n=int(lo_.sum()), mean_resid=float(res[lo_].mean()) if lo_.any() else None),
                   "fitted_log_above_9.8": dict(n=int(hi_.sum()), mean_resid=float(res[hi_].mean()) if hi_.any() else None),
                   "smeared_usd_below_326": int((pu < 326).sum()), "smeared_usd_above_18823": int((pu > 18823).sum()),
                   "raw_exp_fit_below_326": int((raw < 326).sum()), "raw_exp_fit_above_18823": int((raw > 18823).sum())}
    tails[k] = t
chk = tails["M5"]["train"]
tails["_check_vs_m5_json"] = dict(stored=R["m5"]["diagnostics"]["mean_resid_by_fitted_range"], got_lt6=chk["fitted_log_below_6.0"], got_gt9_8=chk["fitted_log_above_9.8"])

# ---------------------------------------------------------------- 6. M5 cut x carat
inf = n5["inf"]; names = n5["names"]; beta, cov = inf["beta"], inf["cov_hc3"]
tcrit = stats.t.ppf(0.975, inf["df"])
cuts = common.LEVELS["cut"][1:]
gi = {c: names.index(f"cut[{c}]") for c in cuts}; di = {c: names.index(f"lc x cut[{c}]") for c in cuts}
delta = {}
for c in cuts:
    j = di[c]; se = float(np.sqrt(cov[j, j]))
    delta[c] = dict(delta=float(beta[j]), se_hc3=se, se_hc3_json=R["m5"]["coefficients"][f"lc x cut[{c}]"]["std_error_hc3"],
                    ci95=[float(beta[j] - tcrit * se), float(beta[j] + tcrit * se)], t_hc3=float(beta[j] / se),
                    alpha=float(beta[gi[c]]), alpha_se_hc3=float(np.sqrt(cov[gi[c], gi[c]])))
carats = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
lcm = m5["lc_mean"]
def contrast(vec):
    est = float(vec @ beta); se = float(np.sqrt(vec @ cov @ vec)); return est, se
def vec_for(c, ell):
    v = np.zeros(len(beta)); v[gi[c]] += 1; v[di[c]] += ell; return v
prem = {}; pair = {}
for c in cuts:
    prem[c] = {}
    for ct in carats:
        ell = np.log(ct) - lcm
        est, se = contrast(vec_for(c, ell))
        lo_, hi_ = est - tcrit * se, est + tcrit * se
        prem[c][str(ct)] = dict(pct=float(np.expm1(est) * 100), ci95_pct=[float(np.expm1(lo_) * 100), float(np.expm1(hi_) * 100)],
                                excludes_0=bool(lo_ > 0 or hi_ < 0), table_value=R["m5"]["cut_premium_over_fair_pct"][c][str(ct)])
# pairwise differences between cuts (log scale -> % of the lower-cut price), all pairs a>b of the project's ordering
import itertools
order = ["Fair"] + cuts
def vec_cut(c, ell):
    return np.zeros(len(beta)) if c == "Fair" else vec_for(c, ell)
for a, b in itertools.combinations(order, 2):
    key = f"{b} minus {a}"; pair[key] = {}
    for ct in carats:
        ell = np.log(ct) - lcm
        est, se = contrast(vec_cut(b, ell) - vec_cut(a, ell))
        lo_, hi_ = est - tcrit * se, est + tcrit * se
        pair[key][str(ct)] = dict(pct=float(np.expm1(est) * 100), ci95_pct=[float(np.expm1(lo_) * 100), float(np.expm1(hi_) * 100)],
                                  excludes_0=bool(lo_ > 0 or hi_ < 0))
edges_c = [0, 0.4, 0.6, 0.9, 1.2, 1.8, np.inf]
labels = ["<0.4", "0.4-<0.6", "0.6-<0.9", "0.9-<1.2", "1.2-<1.8", ">=1.8"]
grp = pd.cut(train.carat, edges_c, right=False, labels=labels)
counts = pd.crosstab(train.cut, grp).reindex(common.LEVELS["cut"])[labels]
counts["total"] = counts.sum(axis=1)
cutx = dict(delta=delta, premium_vs_fair=prem, pairwise=pair, train_counts=counts.to_dict(orient="index"), tcrit=float(tcrit))

# ---------------------------------------------------------------- save
out = dict(verification=ver, per_fold=perfold, unpaired_se=unpaired, paired_differences=pdiff, bootstrap_test=dict(B=B, seed=20261127, results=boot),
           interval_coverage=cover, m4_residual_normality=jb4, tails=tails, m5_cut_by_carat=cutx)
(OUT / "results.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8", newline="\n")
print("ok", ver["max_absdiff"])
