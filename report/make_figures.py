"""Sinh hình, bảng và số liệu cho báo cáo (chạy từ thư mục report/).

    ../.venv/bin/python make_figures.py

Đầu ra:
    figures/*.png          hình dùng trong báo cáo
    generated/numbers.tex  các lệnh \\newcommand cho số liệu trong văn bản
    generated/*.tex        các bảng (nội dung tabular) lấy từ models/results/m1.json đến m5.json
Các số thống kê trong văn bản và bảng đến từ file này hoặc từ models/results/m*.json, common.py và app.py (hàm dự đoán). Số thứ tự, bậc tự do và ngưỡng của giáo trình được gõ tay trong các mục.
"""
from pathlib import Path
import io
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG, GEN = HERE / "figures", HERE / "generated"
FIG.mkdir(exist_ok=True); GEN.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")       # the messages are Vietnamese; a Windows pipe would use cp1252 and fail


def save_png(fig, name):
    """Write figures/<name>, unless the file there already holds the same picture (same size and pixels).
    Matplotlib and zlib builds on other systems write other bytes for identical pixels; keeping the file
    avoids a binary change in git for a figure that did not change."""
    from PIL import Image                         # Pillow is a dependency of matplotlib
    buf = io.BytesIO()
    fig.savefig(buf, format="png"); plt.close(fig)
    path = FIG / name
    if path.exists():
        with Image.open(path) as old, Image.open(io.BytesIO(buf.getvalue())) as new:
            # compare every channel: getbbox() of an RGBA image looks only at the alpha channel (Pillow 10+),
            # so a changed picture with the same size and an opaque background would count as unchanged
            if old.size == new.size and old.convert("RGBA").tobytes() == new.convert("RGBA").tobytes():
                return
    path.write_bytes(buf.getvalue())

sys.path.insert(0, str(ROOT))      # common.py nằm ở thư mục gốc của repo
from common import LEVELS, N_CLEAN, N_RAW, N_TEST, N_TRAIN, clean, load_raw, load_train, masks

# ----------------------------------------------------------------------------- dữ liệu và split
raw = load_raw()
dup, zero, big = masks(raw)
drop = dup | zero | big
df = clean(raw)
train = load_train()
n_test = N_TEST
assert (len(raw), len(df), len(train)) == (N_RAW, N_CLEAN, N_TRAIN)

M = {}                                    # tên lệnh -> giá trị (chuỗi LaTeX)
def fmt(value, d=0):
    """Số dạng LaTeX: dấu trừ toán học, khoảng cách mỏng giữa các nhóm nghìn."""
    s = f"{abs(value):,.{d}f}".replace(",", r"\,")
    return (r"\mn{}" if value < 0 and float(f"{abs(value):.{d}f}") != 0 else "") + s
def num(name, value, d=0):
    M[name] = fmt(value, d)
def put(name, text): M[name] = text

num("nRaw", len(raw)); num("nDup", dup.sum()); num("nZero", zero.sum()); num("nBig", big.sum())
num("nRemoved", drop.sum())
num("nClean", len(df)); num("nTrain", len(train)); num("nTest", n_test)
num("priceMin", raw.price.min()); num("priceMax", raw.price.max())
num("carMin", raw.carat.min(), 2); num("carMax", raw.carat.max(), 2)

# ----------------------------------------------------------------------------- thống kê mô tả (phần training)
train["lp"], train["lc"] = np.log(train.price), np.log(train.carat)
num("skewPrice", stats.skew(train.price), 2); num("skewLogPrice", stats.skew(train.lp), 2)
num("skewCarat", stats.skew(train.carat), 2); num("skewLogCarat", stats.skew(train.lc), 2)
num("medianPrice", train.price.median()); num("meanPrice", train.price.mean())
num("meanPriceTrain", train.price.mean())

def ols_r2(X, y):
    Z = np.column_stack([np.ones(len(X)), X]); b = np.linalg.lstsq(Z, y, rcond=None)[0]
    r = y - Z @ b
    return 1 - (r @ r) / ((y - y.mean()) ** 2).sum()

num_cols = ["carat", "depth", "table", "x", "y", "z"]
A = train[num_cols].values.astype(float)
for j, c in enumerate(num_cols):
    v = 1 / (1 - ols_r2(np.delete(A, j, axis=1), A[:, j]))
    num("vif" + c.capitalize(), v, 1 if v < 10 else 0)
num("corrCaratX", train.carat.corr(train.x), 2)
for c, lv in LEVELS.items():
    code = pd.Categorical(train[c], categories=lv, ordered=True).codes
    num("spear" + c.capitalize(), stats.spearmanr(code, train.price)[0], 2)

by_cut = train.groupby("cut").agg(price=("price", "mean"), carat=("carat", "mean")).reindex(LEVELS["cut"])
for c in LEVELS["cut"]:
    key = c.replace(" ", "")
    num("meanPrice" + key, by_cut.loc[c, "price"]); num("meanCarat" + key, by_cut.loc[c, "carat"], 2)

# số dòng có số đo mâu thuẫn nhau (giống notebook 01, trên các dòng đã làm sạch)
chk = df[["carat", "x", "y", "z", "depth"]].copy()
depth_gap = chk.depth - 100 * 2 * chk.z / (chk.x + chk.y)
fit_v = np.polyfit(np.log(chk.x * chk.y * chk.z), np.log(chk.carat), 1)
vol_gap = np.log(chk.carat) - np.polyval(fit_v, np.log(chk.x * chk.y * chk.z))
num("nInconsistent", ((depth_gap.abs() > 2) | (vol_gap.abs() > 0.15)).sum())
# dòng lệch nhiều nhất: carat ghi trong dòng chia cho carat suy từ thể tích (notebook 01 ô 10 in volume_gap 1.32 trên thang log)
assert vol_gap.loc[vol_gap.abs().idxmax()] > 0                  # văn bản: carat lớn hơn giá trị suy từ thể tích
num("inconsVolMax", np.exp(vol_gap.abs().max()), 1)

# Box-Cox: hồi quy trên (cubic log carat + dummy hạng), giống notebook 01
dummies = pd.concat([pd.get_dummies(pd.Categorical(train[c], categories=lv), drop_first=True) for c, lv in LEVELS.items()], axis=1).values.astype(float)
lcc = train.lc.values - train.lc.mean()
Zb = np.column_stack([np.ones(len(train)), lcc, lcc ** 2, lcc ** 3, dummies])
yv = train.price.values.astype(float)
def bc_ll(lam):
    z = np.log(yv) if abs(lam) < 1e-9 else (yv ** lam - 1) / lam
    b = np.linalg.lstsq(Zb, z, rcond=None)[0]
    rss = ((z - Zb @ b) ** 2).sum()
    return -len(yv) / 2 * np.log(rss / len(yv)) + (lam - 1) * np.log(yv).sum()
grid = np.round(np.arange(-0.30, 0.311, 0.01), 2)
ll = np.array([bc_ll(g) for g in grid])
num("boxcoxLambda", grid[ll.argmax()], 2)
# Vùng tin cậy 95% của hàm hợp lý hồ sơ: các lambda có log-likelihood cách cực đại không quá chi2(1; 0.95)/2
bc_cut = stats.chi2.ppf(0.95, 1) / 2
bc_in = grid[ll >= ll.max() - bc_cut]
num("boxcoxCut", bc_cut, 2); num("boxcoxRegionLo", bc_in.min(), 2); num("boxcoxRegionHi", bc_in.max(), 2)
num("boxcoxGapZero", ll.max() - bc_ll(0.0), 1)                  # log-likelihood tại cực đại trừ tại lambda = 0 (logarit)
assert not bc_in.min() <= 0 <= bc_in.max()                      # văn bản nói vùng 95% không chứa 0
_lam = grid[ll.argmax()]
num("boxcoxCorrLog", np.corrcoef((yv ** _lam - 1) / _lam, np.log(yv))[0, 1], 5)   # biến đổi tại cực đại so với log giá

# Ba dòng có y hoặc z lớn hơn 20 mm: so với kích thước lớn nhất của các viên cùng carat còn lại sau làm sạch
big_rows = raw[big]
assert len(big_rows) == 3 and sorted(big_rows.carat) == [0.51, 0.51, 2.0]
for word, ct in (("Small", 0.51), ("Large", 2.0)):
    rows = big_rows[big_rows.carat == ct]; same = df[df.carat == ct]
    num(f"bigCarat{word}", ct, 2); num(f"bigSize{word}", rows[["y", "z"]].max().max(), 1)
    num(f"bigSameMax{word}", same[["x", "y", "z"]].max().max(), 2); num(f"bigSameN{word}", len(same))
    num(f"bigRatio{word}", rows[["y", "z"]].max().max() / same[["x", "y", "z"]].max().max(), 1)
num("maxXAll", raw.x.max(), 2)

# ----------------------------------------------------------------------------- hình phần Dữ liệu
# Các hình của mục 2 và 3 được vẽ đúng bằng bề rộng in trong báo cáo (TEXTWIDTH nhân với width của \includegraphics),
# nên chữ trên giấy có cỡ bằng PRINT_FONT (khoảng 8 đến 9 pt), không bị thu nhỏ.
TEXTWIDTH = 160 / 25.4                     # \textwidth của báo cáo: A4 với lề trái 30 mm và lề phải 20 mm, tính bằng inch
PRINT_FONT = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}
SMALL_FONT = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7}
with plt.rc_context(PRINT_FONT):                         # Hình fig:distributions, width=\textwidth
    fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.95))
    ax[0].hist(train.price, bins=80, color="#4a78b5"); ax[0].set_title("Giá (USD)"); ax[0].set_xlabel("price"); ax[0].set_ylabel("số kim cương")
    ax[1].hist(train.lp, bins=80, color="#4a78b5"); ax[1].set_title("Logarit của giá"); ax[1].set_xlabel("log(price)")
    ax[2].hist(train.carat, bins=80, color="#4a78b5"); ax[2].set_title("Carat"); ax[2].set_xlabel("carat")
    fig.tight_layout(pad=0.3); save_png(fig, "fig_distributions.png")

with plt.rc_context(SMALL_FONT):                         # Hình fig:price_carat, width=0.51\textwidth
    fig, ax = plt.subplots(1, 2, figsize=(0.51 * TEXTWIDTH, 1.75))
    ax[0].scatter(train.carat, train.price, s=0.5, alpha=0.15, rasterized=True); ax[0].set_xlabel("carat"); ax[0].set_ylabel("price (USD)"); ax[0].set_title("Thang gốc")
    ax[1].scatter(train.lc, train.lp, s=0.5, alpha=0.15, rasterized=True); ax[1].set_xlabel("log(carat)"); ax[1].set_ylabel("log(price)"); ax[1].set_title("Thang logarit")
    fig.tight_layout(pad=0.3); save_png(fig, "fig_price_vs_carat.png")

with plt.rc_context(SMALL_FONT):                         # Hình fig:cut, width=0.44\textwidth
    fig, ax = plt.subplots(1, 2, figsize=(0.44 * TEXTWIDTH, 1.75))
    ax[0].bar(by_cut.index, by_cut.price, color="#4a78b5"); ax[0].set_title("Giá TB theo cut (USD)")
    ax[1].bar(by_cut.index, by_cut.carat, color="#c0722a"); ax[1].set_title("Carat TB theo cut")
    for a in ax: a.tick_params(axis="x", rotation=60)
    fig.tight_layout(pad=0.3); save_png(fig, "fig_cut_confounding.png")

# ----------------------------------------------------------------------------- M1: kiểm tra lại từ models/results/m1.json
res = json.loads((ROOT / "models/results/m1.json").read_text(encoding="utf-8"))
def encode(d):
    codes = [pd.Categorical(d[c], categories=lv, ordered=True).codes for c, lv in LEVELS.items()]
    return np.column_stack([d.carat.values] + codes).astype(float)
Xtr, ytr = encode(train), train.price.values.astype(float)
Z = np.column_stack([np.ones(len(Xtr)), Xtr]); beta = np.linalg.lstsq(Z, ytr, rcond=None)[0]
names = ["intercept", "carat", "cut", "color", "clarity"]
assert np.allclose(beta, [res["coefficients"][n]["estimate"] for n in names], rtol=1e-6), "hệ số khác với models/results/m1.json"
fitted, resid = Z @ beta, ytr - Z @ beta

dec = pd.qcut(fitted, 10, labels=False); sd = pd.Series(resid).groupby(dec).std()
with plt.rc_context(PRINT_FONT):                         # Hình fig:m1resid, width=\textwidth
    fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.15))
    ax[0].scatter(fitted, resid, s=0.5, alpha=0.15, rasterized=True); ax[0].axhline(0, c="r", lw=0.8); ax[0].set_xlabel("giá dự đoán (USD)"); ax[0].set_ylabel("phần dư (USD)"); ax[0].set_title("Phần dư theo giá dự đoán")
    ax[1].bar(range(1, 11), sd.values, color="#4a78b5"); ax[1].set_xlabel("thập phân vị của giá dự đoán"); ax[1].set_ylabel("độ lệch chuẩn (USD)"); ax[1].set_title("Độ lệch chuẩn phần dư")
    ax[1].set_xticks(range(1, 11))
    stats.probplot(resid, dist="norm", plot=ax[2]); ax[2].set_title("Q-Q plot"); ax[2].set_xlabel("phân vị lý thuyết"); ax[2].set_ylabel("phân vị mẫu (USD)")
    ax[2].get_lines()[0].set_markersize(1.5)
    fig.tight_layout(pad=0.3); save_png(fig, "fig_m1_residuals.png")

# ----------------------------------------------------------------------------- M1: số trong văn bản và bảng
co, fi, dg, cv, te = res["coefficients"], res["fit"], res["diagnostics"], res["cv"], res["test"]
num("mOneRsq", fi["r2"], 4); num("mOneRsqPct", 100 * fi["r2"], 1); num("mOneSigma", fi["sigma"]); num("mOneF", fi["F"]); num("mOneDf", fi["df_resid"])
for n_ in names:
    num("mOneB" + n_.capitalize(), co[n_]["estimate"], 0 if abs(co[n_]["estimate"]) > 100 else 2)
num("mOneTMin", min(abs(co[n_]["t"]) for n_ in names), 0)
num("mOneHcMinT", min(abs(co[n_]["estimate"] / co[n_]["std_error_hc3"]) for n_ in names if n_ != "intercept"), 0)
num("mOneVifMin", min(res["vif"].values()), 2); num("mOneVifMax", max(res["vif"].values()), 2)
num("mOneNegShare", 100 * dg["share_negative_fitted"], 1); num("mOneSdMin", min(dg["sd_by_decile"])); num("mOneSdMax", max(dg["sd_by_decile"]))
num("mOneSdRatio", dg["sd_ratio"], 1); num("mOneKurt", dg["excess_kurtosis"], 1); num("mOneSkew", dg["skewness"], 2)
num("mOneBP", dg["breusch_pagan_lm"]); num("mOneJB", dg["jarque_bera"])
num("mOneSeCarat", co["carat"]["std_error"], 2); num("mOneHcCarat", co["carat"]["std_error_hc3"], 2)
num("mOneMaeUp", 100 * (te["MAE"] / cv["MAE"]["mean"] - 1), 1); num("mOneRmseUp", 100 * (te["RMSE"] / cv["RMSE"]["mean"] - 1), 1)
num("mOneMaxCaratNeg", dg["max_carat_negative_fitted"], 2)
num("meanPriceDiff", te["mean_price_diff"]); num("meanPriceDiffSe", te["mean_price_diff_se"]); num("meanPriceDiffZ", te["mean_price_diff_z"], 1)
num("meanPriceTest", te["mean_price_test"]); num("mOneNegShareTest", 100 * te["share_negative_predictions"], 1)
for k in ("MAE", "RMSE", "R2", "MAPE"):
    d = 4 if k == "R2" else (1 if k == "MAPE" else 0)
    key = k.replace("R2", "Rsq")                 # tên lệnh LaTeX không được chứa chữ số
    num("mOneCv" + key, cv[k]["mean"], d); num("mOneCvSe" + key, cv[k]["std_error"], d if k != "R2" else 4)
    num("mOneTest" + key, te[k], d)

def pfmt(p):
    """p-value dưới 1e-16 chỉ ghi là nhỏ hơn 1e-16 (dưới ngưỡng này số không còn ý nghĩa)."""
    return r"$<10^{-16}$" if p < 1e-16 else f"${p:.1e}$"
rows = []
label = {"intercept": r"Hệ số chặn $w_0$", "carat": r"\texttt{carat} $w_1$", "cut": r"\texttt{cut} $w_2$", "color": r"\texttt{color} $w_3$", "clarity": r"\texttt{clarity} $w_4$"}
for n_ in names:
    c = co[n_]
    rows.append(f"{label[n_]} & {fmt(c['estimate'], 2)} & {fmt(c['std_error'], 2)} & {fmt(c['t'], 1)} & {pfmt(c['p_value'])} & {fmt(c['std_error_hc3'], 2)} \\\\")
def table(width, cols, header, body_rows):
    """Một môi trường tabularx hoàn chỉnh. Phải \\input cả bảng: \\input bên trong tabularx gây lỗi \\noalign."""
    return (f"\\begin{{tabularx}}{{{width}}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            + "\n".join(body_rows) + "\n\\bottomrule\n\\end{tabularx}\n")

(GEN / "m1_coef.tex").write_text(table(
    r"\textwidth", r">{\raggedright\arraybackslash}X r r r r r",
    r"\textbf{Hệ số} & \textbf{Ước lượng} & \textbf{Sai số chuẩn} & \textbf{$t$} & \textbf{p-value} & \textbf{SE (HC3)}", rows), encoding="utf-8", newline="\n")

metric_rows = [
    ("MAE (USD)", cv["MAE"], te["MAE"], 0), ("RMSE (USD)", cv["RMSE"], te["RMSE"], 0),
    (r"$R^2$", cv["R2"], te["R2"], 4), ("MAPE (\\%)", cv["MAPE"], te["MAPE"], 1)]
lines = []
for nm, c, t, d in metric_rows:
    lines.append(f"{nm} & {fmt(c['mean'], d)} $\\pm$ {fmt(c['std_error'], d if d else 1)} & {fmt(t, d)} \\\\")
(GEN / "m1_metrics.tex").write_text(table(
    r"0.8\textwidth", "X r r", r"\textbf{Độ đo} & \textbf{Kiểm định chéo (huấn luyện)} & \textbf{Tập kiểm tra}", lines), encoding="utf-8", newline="\n")

# ============================================================================= M2 đến M5, so sánh, thông tin AIC/BIC (cho các mục M2-M5, Đánh giá, Ứng dụng)
# Mọi số đến từ models/results/m*.json, từ common.py hoặc từ chính code dự đoán của app.py. Không gõ tay số nào.
from common import FEATURES, aic_bic, load_test, metrics, price_scale_criteria
_old = dict(M)                                    # để kiểm tra không lệnh cũ nào bị đổi

sys.dont_write_bytecode = True                    # không ghi app.*.pyc vào thư mục gốc của repo
try:
    import app                                    # dùng đúng hàm predict của ứng dụng
except ModuleNotFoundError:                       # môi trường không có streamlit/altair: app.py chỉ dùng chúng làm decorator và giao diện
    import types
    _deco = lambda f=None, **kw: f if f is not None else (lambda g: g)
    _st = types.ModuleType("streamlit"); _st.cache_data = _st.cache_resource = _deco
    sys.modules.update(streamlit=_st, altair=types.ModuleType("altair"))
    import app
models = app.load_models()

R = {i: json.loads((ROOT / f"models/results/m{i}.json").read_text(encoding="utf-8")) for i in range(1, 6)}
PFX = {1: "mOne", 2: "mTwo", 3: "mThree", 4: "mFour", 5: "mFive"}
KEY = {"MAE": "MAE", "RMSE": "RMSE", "R2": "Rsq", "MAPE": "MAPE", "RMSE_log": "RMSElog", "R2_log": "RsqLog"}   # tên số liệu -> hậu tố lệnh
HEAD = {"MAE": "MAE (USD)", "RMSE": "RMSE (USD)", "R2": r"$R^2$", "MAPE": r"MAPE (\%)", "RMSE_log": r"RMSE của $\log$ giá", "R2_log": r"$R^2$ của $\log$ giá"}
DIG = {"MAE": 0, "RMSE": 0, "R2": 4, "MAPE": 1, "RMSE_log": 4, "R2_log": 4}        # số chữ số thập phân của giá trị
DIG_SE = {"MAE": 1, "RMSE": 1, "R2": 4, "MAPE": 2, "RMSE_log": 4, "R2_log": 4}     # của sai số chuẩn và của mức cải thiện
have = {i: set() for i in range(2, 6)}            # hậu tố lệnh đã tạo cho từng mô hình, để báo lệnh chỉ có ở vài mô hình

def dig(o, *path):
    """o[p1][p2]... hoặc None nếu thiếu một khoá."""
    for p in path:
        if not isinstance(o, dict) or p not in o:
            return None
        o = o[p]
    return o
def mnum(i, suffix, value, d=0):
    """Lệnh PFX[i]+suffix. Bỏ qua im lặng nếu JSON của mô hình không có giá trị."""
    if value is None:
        return
    assert PFX[i] + suffix not in M, f"trùng tên lệnh {PFX[i] + suffix}"
    num(PFX[i] + suffix, value, d)
    if i in have: have[i].add(suffix)
def tt(s): return r"\texttt{" + s.replace("_", r"\_") + "}"
def grade_word(s):
    """Tên mức hạng dùng trong tên lệnh: bỏ khoảng trắng, chữ số thành chữ (SI2 -> SITwo)."""
    for dg_, w in {"1": "One", "2": "Two"}.items(): s = s.replace(dg_, w)
    return s.replace(" ", "")
def dummy_key(i, g, lv): return f"{g}[{lv}]" if i == 5 else f"{g}_{lv}"
def pct(b): return 100 * (np.exp(b) - 1)

# --- đối chiếu code dự đoán của app.py với kết quả đã lưu, và số liệu tập kiểm tra
test = load_test()
pred_test = {i: app.predict(f"M{i}", test[FEATURES], models) for i in range(1, 6)}
for i in range(1, 6):
    got, saved = metrics(test.price, pred_test[i]), R[i]["test"]
    for k in ("MAE", "RMSE", "MAPE"):
        assert abs(got[k] - saved[k]) < 0.005, f"M{i} {k}: tính lại {got[k]} khác JSON {saved[k]}"
    assert abs(got["R2"] - saved["R2"]) < 5e-5
TEST = {i: dict(R[i]["test"]) for i in range(1, 6)}
# R2 của log giá trên tập kiểm tra = 1 - RMSE_log^2 / phương sai của log giá. Kiểm lại với M3-M5 rồi dùng cho M2 (JSON của M2 thiếu).
_sst = np.var(np.log(test.price.values))
for i in (3, 4, 5):
    assert abs(1 - TEST[i]["RMSE_log"] ** 2 / _sst - TEST[i]["R2_log"]) < 1e-6
TEST[2]["R2_log"] = 1 - TEST[2]["RMSE_log"] ** 2 / _sst

# --- thông tin AIC, BIC trên thang giá (common.price_scale_criteria) và trên thang log giá
ic = price_scale_criteria()
for i in range(1, 6):
    row = ic.loc[f"M{i}"]
    assert int(row["k"]) == len(R[i]["coefficients"])
    mnum(i, "AICp", row["AIC"]); mnum(i, "BICp", row["BIC"]); mnum(i, "dAICp", row["dAIC"]); mnum(i, "dBICp", row["dBIC"])
(GEN / "ic_table.tex").write_text(table(
    r"0.8\textwidth", "X r r r r r", r"\textbf{Mô hình} & \textbf{$k$} & \textbf{AIC} & \textbf{BIC} & \textbf{$\Delta$AIC} & \textbf{$\Delta$BIC}",
    [f"M{i} & {int(ic.loc[f'M{i}', 'k'])} & {fmt(ic.loc[f'M{i}', 'AIC'])} & {fmt(ic.loc[f'M{i}', 'BIC'])} & {fmt(ic.loc[f'M{i}', 'dAIC'])} & {fmt(ic.loc[f'M{i}', 'dBIC'])} \\\\"
     for i in range(1, 6)]), encoding="utf-8", newline="\n")

# --- lệnh cho từng mô hình M2 đến M5
stone = pd.DataFrame([{"carat": 1.0, "cut": "Ideal", "color": "G", "clarity": "VS2"}])     # viên mẫu 1 ct Ideal G VS2
for i in range(1, 6):
    ex = float(app.predict(f"M{i}", stone, models)[0])
    saved_ex = dig(R[i], "example_prediction", "point_usd")
    assert saved_ex is None or abs(ex - saved_ex) < 0.01
    mnum(i, "Example", ex)

prem = {}                                                      # prem[i][(nhóm, mức)] = % thay đổi giá so với mức thấp nhất
for i in (3, 4, 5):
    prem[i] = {(g, lv): pct(R[i]["coefficients"][dummy_key(i, g, lv)]["estimate"]) for g, lvs in LEVELS.items() for lv in lvs[1:]}
for k, v in R[5]["grade_premium_pct"].items():                  # M5: số trong JSON (tại carat trung bình nhân) khớp với hệ số
    g, lv = k[:-1].split("[")
    assert abs(prem[5][(g, lv)] - v["pct"]) < 1e-6, k
    prem[5][(g, lv)] = v["pct"]
assert f"{prem[3][('cut', 'Ideal')]:.2f}" == "17.30"             # app test dùng 17.2967

for i in (2, 3, 4, 5):
    r, fi, dg, te, cv, co = R[i], R[i]["fit"], R[i]["diagnostics"], TEST[i], R[i]["cv"], R[i]["coefficients"]
    assert r["n_train"] == N_TRAIN and (r.get("n_test", N_TEST) == N_TEST)
    mnum(i, "SigmaLog", fi.get("sigma_log", fi.get("sigma")), 4)
    mnum(i, "RsqLog", fi.get("r2_log", fi.get("r2")), 4); mnum(i, "RsqAdjLog", fi.get("r2_adj_log", fi.get("r2_adj")), 4)
    mnum(i, "F", fi["F"]); mnum(i, "Df", fi["df_resid"])
    mnum(i, "K", len(co))
    mnum(i, "SdRatio", dg["sd_ratio"], 1); mnum(i, "Kurt", dg["excess_kurtosis"], 1); mnum(i, "Skew", dg["skewness"], 2)
    mnum(i, "BP", dg["breusch_pagan_lm"]); mnum(i, "BPdf", dg.get("breusch_pagan_df")); mnum(i, "JB", dg.get("jarque_bera"))
    sm = r.get("smearing_factor", r.get("smearing")); sm = sm["duan"] if isinstance(sm, dict) else sm
    mnum(i, "Duan", sm, 4)
    # AIC và BIC trên thang log giá: lấy từ JSON, riêng M4 tính từ sigma và bậc tự do bằng đúng công thức của common.aic_bic
    rss_k = (fi.get("sigma_log", fi.get("sigma")) ** 2 * fi["df_resid"], N_TRAIN - fi["df_resid"])
    a_, b_ = aic_bic(rss_k[0], rss_k[1], N_TRAIN)
    jc = r.get("information_criteria")
    if jc: assert np.isclose(a_, jc["AIC"], rtol=1e-6) and np.isclose(b_, jc["BIC"], rtol=1e-6) and jc["n_params"] == len(co)
    mnum(i, "AIC", jc["AIC"] if jc else a_); mnum(i, "BIC", jc["BIC"] if jc else b_)
    for k in DIG:
        mnum(i, "Test" + KEY[k], te.get(k), DIG[k])
        mnum(i, "Cv" + KEY[k], dig(cv, k, "mean"), DIG[k]); mnum(i, "CvSe" + KEY[k], dig(cv, k, "std_error"), DIG_SE[k])
    for k in ("MAE", "RMSE"):                                   # số tính lại độc lập từ app.predict khớp macro tới 2 chữ số
        assert abs(metrics(test.price, pred_test[i])[k] - R[i]["test"][k]) < 0.005
        assert M[PFX[i] + "Test" + k] == fmt(R[i]["test"][k], 0)
    mnum(i, "TotalRatio", te.get("total_predicted_over_actual", te.get("pred_over_actual_total")), 4)
    mnum(i, "SmallestPred", te.get("smallest_prediction"))
    for j, key in (("Lo", 0), ("Hi", 1)):
        mnum(i, "ExampleCi" + j, (dig(r, "example_prediction", "ci95_mean_usd") or [None, None])[key])
        mnum(i, "ExamplePi" + j, (dig(r, "example_prediction", "pi95_one_stone_usd") or [None, None])[key])
    cal = dig(r, "calibration_by_actual_price_decile_out_of_fold", "ratio_smeared")
    if cal:
        mnum(i, "CalibFirst", cal[0], 3); mnum(i, "CalibLast", cal[-1], 3); mnum(i, "CalibMin", min(cal), 3); mnum(i, "CalibMax", max(cal), 3)
    if i in (2, 3):
        mnum(i, "VifMax", max(r["vif"].values()), 2)
        mnum(i, "Elast", co["log_carat"]["estimate"], 3)
        ci_ = co["log_carat"].get("ci95")
        if ci_: mnum(i, "ElastLo", ci_[0], 3); mnum(i, "ElastHi", ci_[1], 3)
    if i in (3, 5):
        mnum(i, "GvifAdjMax", max(v.get("GVIF_adjusted", v.get("gvif_adj")) for v in r["gvif"].values()), 2)
    # cải thiện so với mô hình liền trước trên cùng 5 fold (trung bình chênh lệch, sai số chuẩn ghép cặp, số fold tốt hơn)
    gk = next((k for k in r if k.startswith("cv_paired_gain_over_")), None)
    for k, v in (r[gk] if gk else {}).items():
        mnum(i, "Gain" + KEY[k], v["mean_gain"], DIG_SE[k]); mnum(i, "GainSe" + KEY[k], v["paired_se"], DIG_SE[k]); mnum(i, "GainFolds" + KEY[k], v["folds_better"])
    if i > 2:                                                   # M2 mã hoá hạng bằng số nguyên, không có % theo mức
        for g, lvs in LEVELS.items():
            for lv in lvs[1:]:
                mnum(i, "Prem" + g.capitalize() + grade_word(lv), prem[i][(g, lv)], 1)
# M4: kiểm định phi tuyến so với M3, M5: kiểm định tích log(carat) x cut, cải thiện của M5 so với M4 trên 5 fold, phạm vi dự đoán
jt = R[4]["joint_tests"]["nonlinearity_vs_M3"]
mnum(4, "FNonlin", jt["F"], 1); mnum(4, "FNonlinDfNum", jt["df_num"]); mnum(4, "FNonlinDfDen", jt["df_den"])
ji = R[5]["joint_f_tests"]["lc x cut terms (M5 vs M4)"]
mnum(5, "FInter", ji["F"], 1); mnum(5, "FInterDfNum", ji["extra_params"])
gain54 = np.array(R[5]["cv_paired_rmse_log_m4_minus_m5"])
mnum(5, "GainRMSElog", gain54.mean(), 4); mnum(5, "GainSeRMSElog", gain54.std(ddof=1) / np.sqrt(len(gain54)), 4); mnum(5, "GainFoldsRMSElog", (gain54 > 0).sum())
t5, e5 = R[5]["test"], R[5]["elasticity_fair_grid"]
mnum(5, "Cover", 100 * t5["interval95_coverage"], 1); mnum(5, "Outside", t5["n_outside_train_carat_range"]); mnum(5, "GeoMeanCarat", R[5]["geometric_mean_carat"], 3)
mnum(5, "ElastMin", e5["min"], 2); mnum(5, "ElastMax", e5["max"], 2)
mnum(5, "ElastMinCarat", e5["carat"][int(np.argmin(e5["elasticity"]))], 2); mnum(5, "ElastMaxCarat", e5["carat"][int(np.argmax(e5["elasticity"]))], 2)
assert abs(min(e5["elasticity"]) - e5["min"]) < 1e-9 and abs(max(e5["elasticity"]) - e5["max"]) < 1e-9
assert all(M[k] == v for k, v in _old.items())

# ----------------------------------------------------------------------------- bảng
def stat_row(label, c, d, extra=""):
    return f"{label} & {fmt(c['estimate'], d)} & {fmt(c['std_error'], d)} & {fmt(c['t'], 1)} & {pfmt(c['p_value'])} & {fmt(c['std_error_hc3'], d)}{extra} \\\\"
HDR = r"\textbf{Hệ số} & \textbf{Ước lượng} & \textbf{Sai số chuẩn} & \textbf{$t$} & \textbf{p-value} & \textbf{SE (HC3)}"
co2 = R[2]["coefficients"]
lab2 = {"intercept": r"Hệ số chặn $w_0$", "log_carat": r"$\log(\texttt{carat})$ (đã trừ trung bình) $w_1$", "cut": r"\texttt{cut} $w_2$", "color": r"\texttt{color} $w_3$", "clarity": r"\texttt{clarity} $w_4$"}
(GEN / "m2_coef.tex").write_text(table(r"\textwidth", r">{\raggedright\arraybackslash}X r r r r r", HDR, [stat_row(lab2[n_], co2[n_], 4) for n_ in lab2]), encoding="utf-8", newline="\n")

co3 = R[3]["coefficients"]; rows3 = []
for n_, c in co3.items():
    if n_ in ("intercept", "log_carat"):
        rows3.append(stat_row({"intercept": r"Hệ số chặn $w_0$", "log_carat": r"$\log(\texttt{carat})$ (đã trừ trung bình)"}[n_], c, 4, " & "))
    else:
        g, lv = n_.split("_", 1)
        rows3.append(stat_row(f"{tt(g)}: {lv}", c, 4, f" & {fmt(pct(c['estimate']), 1)}"))
(GEN / "m3_coef.tex").write_text(table(
    r"\textwidth", r">{\raggedright\arraybackslash}X r r r r r r", HDR + r" & \textbf{Thay đổi giá (\%)}", rows3), encoding="utf-8", newline="\n")

prem_rows = []
for gi, (g, lvs) in enumerate(LEVELS.items()):
    if gi: prem_rows.append(r"\midrule")
    prem_rows += [f"{tt(g)}: {lv} & " + " & ".join(fmt(prem[i][(g, lv)], 1) for i in (3, 4, 5)) + r" \\" for lv in lvs[1:]]
(GEN / "grade_premium.tex").write_text(table(
    r"0.8\textwidth", "X r r r", r"\textbf{Mức hạng so với mức thấp nhất} & \textbf{M3 (\%)} & \textbf{M4 (\%)} & \textbf{M5 (\%)}", prem_rows), encoding="utf-8", newline="\n")

def cell(v, k, se=None):
    if v is None: return "--"
    return fmt(v, DIG[k]) + (f" $\\pm$ {fmt(se, DIG_SE[k])}" if se is not None else "")
ks = list(DIG); head = r"\textbf{Mô hình} & " + " & ".join(rf"\textbf{{{HEAD[k]}}}" for k in ks)
# Một bảng (Bảng tab:eval-metrics): tập kiểm tra ở trên, kiểm định chéo ở dưới, cùng các cột
(GEN / "compare_metrics.tex").write_text(table(r"\textwidth", "X " + "r " * 6, head,
    [r"\multicolumn{7}{@{}l}{\textit{Tập kiểm tra (chấm một lần)}} \\"] + [f"M{i} & " + " & ".join(cell(TEST[i].get(k), k) for k in ks) + r" \\" for i in range(1, 6)]
    + [r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Kiểm định chéo 5 phần: trung bình $\pm$ sai số chuẩn}} \\"]
    + [f"M{i} & " + " & ".join(cell(dig(R[i]["cv"], k, "mean"), k, dig(R[i]["cv"], k, "std_error")) for k in ks) + r" \\" for i in range(1, 6)]), encoding="utf-8", newline="\n")
# Bảng kiểm định theo khối của M4 và M5 (block_tests.tex) được ghi ở phần extras.json bên dưới: nó bỏ các kiểm định
# đã có ở các bảng của models/evaluation_extras.ipynb (F tổng thể, các cặp lồng nhau) và cần extras.json để kiểm tra điều đó.
# Bảng phần trăm cut theo carat của M5 đã bỏ: các số đó là phần đầu của bảng phương pháp delta (tab_delta_method.tex).

# ----------------------------------------------------------------------------- hình
BLUE, COPPER = "#4a78b5", "#c0722a"
COL = {1: "#7f7f7f", 2: COPPER, 3: BLUE, 4: "#2e8b57", 5: "#b03a48"}

fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"width_ratios": [5, 4]})
for a, ids, k, d, yl in ((ax[0], range(1, 6), "MAE", 0, "MAE trên tập kiểm tra (USD)"), (ax[1], range(2, 6), "RMSE_log", 4, "RMSE của log giá, tập kiểm tra")):
    vals = [TEST[i][k] for i in ids]
    bars = a.bar([f"M{i}" for i in ids], vals, color=[COL[i] for i in ids])
    for b_, v in zip(bars, vals): a.text(b_.get_x() + b_.get_width() / 2, v, f"{v:,.{d}f}", ha="center", va="bottom", fontsize=8)
    a.set_ylabel(yl); a.set_ylim(0, max(vals) * 1.12); a.grid(axis="x", visible=False)
fig.tight_layout(); save_png(fig, "fig_compare_models.png")

gr = dict(cut="Very Good", color="G", clarity="VS2")                      # viên tham chiếu
grid_ = pd.DataFrame({"carat": np.linspace(0.3, 2.5, 221), **gr})
same = train[(train.cut == gr["cut"]) & (train.color == gr["color"]) & (train.clarity == gr["clarity"])]
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.scatter(same.carat, same.price, s=6, color="#999999", alpha=0.35, label=f"viên huấn luyện cùng hạng ({len(same)})", zorder=1)
for i in range(1, 6):
    ax.plot(grid_.carat, app.predict(f"M{i}", grid_[FEATURES], models), color=COL[i], lw=1.6, ls="--" if i == 1 else "-", label=f"M{i}", zorder=2)
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("carat"); ax.set_ylabel("giá dự đoán (USD)"); ax.set_xlim(0.3, 2.5)
ax.legend(fontsize=8, ncol=2, loc="upper left"); fig.tight_layout(); save_png(fig, "fig_fitted_curves.png")

sd_dec = {i: dig(R[i], "diagnostics", "sd_by_fitted_decile") or dig(R[i], "diagnostics", "sd_by_decile") for i in range(1, 6)}
assert all(v is not None and len(v) == 10 for v in sd_dec.values())
fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"width_ratios": [1, 1.4]})
ax[0].plot(range(1, 11), sd_dec[1], "o-", color=COL[1], ms=4); ax[0].set_ylabel("độ lệch chuẩn phần dư (USD)"); ax[0].legend(["M1"], fontsize=8, loc="upper left")
for i in range(2, 6): ax[1].plot(range(1, 11), sd_dec[i], "o-", color=COL[i], ms=4, label=f"M{i}")
ax[1].set_ylabel("độ lệch chuẩn phần dư (log giá)"); ax[1].legend(fontsize=8, ncol=2, loc="upper center")
for a in ax: a.set_xlabel("thập phân vị của giá trị khớp"); a.set_xticks(range(1, 11))
fig.tight_layout(); save_png(fig, "fig_resid_sd_by_decile.png")

# ============================================================================= số liệu bổ sung (extra/results.json)
# Tính sau khi đã chọn mô hình, bằng chính hàm của dự án (extra/run_all.py): so sánh ghép cặp theo phần,
# bootstrap trên tập kiểm tra, độ phủ khoảng dự đoán của M2..M5, Jarque-Bera của M4, đuôi giá khớp, khoảng tin cậy của Bảng cut x carat.
# Không số nào trong số này được dùng để chọn mô hình hay thay đổi một con số của mục 3 đến mục 5 đã có.
X = json.loads((ROOT / "report/extra/results.json").read_text(encoding="utf-8"))
assert X["verification"]["max_absdiff"] < 1e-8                                   # chạy lại khớp các số đã lưu
for k, v in X["paired_differences"]["M5-M4"].items():
    tag = {"MAE_USD": "MAE", "RMSE_USD": "RMSE", "MAPE_%": "MAPE", "RMSE_log": "RMSElog"}[k]
    d = 4 if tag == "RMSElog" else (3 if tag == "MAPE" else 1)
    num(f"pairD{tag}", v["mean_diff"], d); num(f"pairSE{tag}", v["paired_se"], d)
    num(f"pairBetter{tag}", v["folds_first_better"])                              # số phần M5 tốt hơn M4
for k, v in X["paired_differences"]["M4-M3"].items():
    tag = {"MAE_USD": "MAE", "RMSE_USD": "RMSE", "MAPE_%": "MAPE", "RMSE_log": "RMSElog"}[k]
    num(f"pairFourThree{tag}", -v["mean_diff"], 4 if tag == "RMSElog" else 1)
    num(f"pairFourThreeSE{tag}", v["paired_se"], 4 if tag == "RMSElog" else 1); num(f"pairFourThreeBetter{tag}", v["folds_first_better"])
# Bootstrap của hiệu M5 - M4 trên tập kiểm tra và độ phủ của khoảng dự đoán: lấy từ models/results/extras.json
# (models/evaluation_extras.ipynb). Bootstrap có hạt giống ghi rõ (bảng ../models/tables/tab_bootstrap_m5_m4.tex);
# độ phủ tính bằng đúng các hàm của app.py, nên báo cáo, ứng dụng và kiểm thử dùng cùng một cách tính.
E = json.loads((ROOT / "models/results/extras.json").read_text(encoding="utf-8"))
BS = E["bootstrap_m5_minus_m4_test"]
for k, tag, d in [("MAE", "MAE", 2), ("RMSE", "RMSE", 2), ("MAPE", "MAPE", 3), ("RMSE_log", "RMSElog", 4)]:
    b = BS["table"][k]
    num(f"boot{tag}", b["M5_minus_M4"], d); num(f"boot{tag}Lo", b["ci_low"], d); num(f"boot{tag}Hi", b["ci_high"], d)
    assert b["interval_contains_0"] == (b["ci_low"] < 0 < b["ci_high"]) == (tag in ("MAE", "RMSE"))   # văn bản: chỉ MAPE và RMSE log tách khỏi 0
num("bootB", BS["B"]); put("bootSeed", str(BS["seed"]))
W = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}               # hậu tố chữ cho tên lệnh (LaTeX không cho chữ số trong tên lệnh)
T14 = E["interval_test_part"]["table_14"]
cov_rows = []
for i in range(2, 6):
    t14 = T14[f"M{i}"]
    assert abs(t14["coverage_pct"] / 100 - E["interval_coverage_test"][f"M{i}"]) < 1e-12        # đúng con số ứng dụng hiển thị
    # Cách tính của notebook (extra/results.json, m5.json) chỉ khác ở các viên nằm đúng trên một đầu khoảng (số thực bằng nhau)
    assert abs(t14["coverage_pct"] / 100 - X["interval_coverage"][f"M{i}"]["overall"]["coverage"]) <= t14["stones_on_a_bound"] / N_TEST + 1e-12
    num(f"cover{W[i]}", t14["coverage_pct"], 1)
    cov_rows.append(f"M{i} & {fmt(t14['coverage_pct'], 1)} & {fmt(t14['band_min_pct'], 1)} -- {fmt(t14['band_max_pct'], 1)} & "
                    f"{fmt(t14['below_pct'], 1)} / {fmt(t14['above_pct'], 1)} & {fmt(t14['mean_width_usd'])} \\\\")
num("coverBandMin", min(T14[f"M{i}"]["band_min_pct"] for i in range(2, 6)), 1)
num("coverBandMax", max(T14[f"M{i}"]["band_max_pct"] for i in range(2, 6)), 1)
num("coverMin", min(T14[f"M{i}"]["coverage_pct"] for i in range(2, 6)), 1); num("coverMax", max(T14[f"M{i}"]["coverage_pct"] for i in range(2, 6)), 1)
assert abs(X["interval_coverage"]["M5"]["overall"]["coverage"] - R[5]["test"]["interval95_coverage"]) < 1e-9
GROUPS = E["interval_test_part"]["by_group"]
n_band = np.mean([g["n"] for g in GROUPS if g["group"] == "app band"])
num("coverHalfAll", 100 * 1.96 * np.sqrt(0.95 * 0.05 / N_TEST), 1)       # nửa độ rộng 95% của một tỉ lệ nhị thức quanh 95%
num("coverHalfBand", 100 * 1.96 * np.sqrt(0.95 * 0.05 / n_band), 1); num("coverBandN", round(n_band, -1))
(GEN / "coverage_table.tex").write_text(table(
    r"\textwidth", "X r r r r",                     # một cột X để tabularx giãn đúng \textwidth (cột l gây underfull)
    r"\textbf{Mô hình} & \textbf{Độ phủ (\%)} & \textbf{Theo 5 dải (\%)} & \textbf{Dưới / trên (\%)} & \textbf{Rộng TB (USD)}", cov_rows), encoding="utf-8", newline="\n")
jb = X["m4_residual_normality"]; num("mFourJB", jb["jarque_bera"])
assert abs(jb["skewness"] - jb["stored_skew"]) < 1e-9 and abs(jb["excess_kurtosis"] - jb["stored_excess_kurtosis"]) < 1e-9
for i in range(2, 6):
    t = X["tails"][f"M{i}"]
    num(f"tailLoN{W[i]}", t["train"]["fitted_log_below_6.0"]["n"]); num(f"tailLoMean{W[i]}", t["train"]["fitted_log_below_6.0"]["mean_resid"], 3)
    num(f"tailHiN{W[i]}", t["train"]["fitted_log_above_9.8"]["n"]); num(f"tailHiMean{W[i]}", t["train"]["fitted_log_above_9.8"]["mean_resid"], 3)
    num(f"tailOutLo{W[i]}", t["train"]["smeared_usd_below_326"]); num(f"tailOutHi{W[i]}", t["train"]["smeared_usd_above_18823"])
    num(f"tailOutLoTest{W[i]}", t["test"]["smeared_usd_below_326"]); num(f"tailOutHiTest{W[i]}", t["test"]["smeared_usd_above_18823"])
cut = X["m5_cut_by_carat"]
for lv, nm in [("Good", "Good"), ("Very Good", "VeryGood"), ("Premium", "Premium"), ("Ideal", "Ideal")]:
    num(f"delta{nm}", cut["delta"][lv]["delta"], 3); num(f"deltaSE{nm}", cut["delta"][lv]["se_hc3"], 3)
num("deltaPremiumLo", cut["delta"]["Premium"]["ci95"][0], 3); num("deltaPremiumHi", cut["delta"]["Premium"]["ci95"][1], 3)
# p của δ Premium (t theo HC3, bậc tự do của phần dư M5), nhắc ở mục Giới hạn khi nói về hiệu chỉnh cho nhiều kiểm định
p_prem = 2 * stats.t.sf(abs(cut["delta"]["Premium"]["t_hc3"]), R[5]["fit"]["df_resid"])
assert 0.01 < p_prem < 0.05 and cut["delta"]["Premium"]["ci95"][0] > 0             # văn bản: tách khỏi 0 nhưng p chỉ quanh 0.03
num("deltaPremiumP", p_prem, 2)
num("fairBelowSmall", cut["train_counts"]["Fair"]["<0.4"])
num("mFiveWald", R[5]["joint_wald_hc3"]["lc x cut"]["wald"], 1)

# ============================================================================= số liệu của models/evaluation_extras.ipynb (extras.json)
# Kiểm định F, chọn biến, ảnh hưởng, độc lập, hiệu chỉnh, độ phủ theo nhóm, phương pháp delta. Các bảng đầy đủ
# nằm ở ../models/tables/*.tex (notebook ghi); ở đây chỉ tạo các số được nhắc trong văn bản.
OF = E["overall_f"]
assert all(OF[f"M{i}"]["p_F"] < 1e-16 and OF[f"M{i}"]["p_wald_hc3"] < 1e-16 for i in range(1, 6))
assert abs(OF["M1"]["F"] / R[1]["fit"]["F"] - 1) < 1e-6                         # cùng F với m1.json
NT = E["nested_tests"]
for key, word in (("M2 in M3", "TwoThree"), ("M3 in M4", "ThreeFour"), ("M4 in M5", "FourFive")):
    v = NT[key]
    assert v["p_F"] < 1e-16 and v["p_wald_hc3"] < 1e-16
    num(f"nest{word}F", v["F"], 1); num(f"nest{word}DfOne", v["df1"]); num(f"nest{word}DfTwo", v["df2"]); num(f"nest{word}Wq", v["wald_hc3_per_df"], 1)
assert f"{NT['M3 in M4']['F']:.1f}" == f"{R[4]['joint_tests']['nonlinearity_vs_M3']['F']:.1f}"          # cùng kiểm định với m4.json
assert f"{NT['M4 in M5']['F']:.1f}" == f"{R[5]['joint_f_tests']['lc x cut terms (M5 vs M4)']['F']:.1f}"  # và với m5.json
num("nestWqMin", min(v["wald_hc3_per_df"] for v in NT.values()), 1); num("nestWqMax", max(v["wald_hc3_per_df"] for v in NT.values()), 1)

# Bảng kiểm định theo khối của M4 và M5 (Bảng tab:joint): chỉ các khối không có ở bảng F tổng thể
# (../models/tables/tab_overall_f.tex) và bảng lồng nhau (tab_nested_f.tex). Các kiểm định bị bỏ trùng với hai bảng đó:
J4, J5, W5 = R[4]["joint_tests"], R[5]["joint_f_tests"], R[5]["joint_wald_hc3"]
assert set(J4) == {"all_slopes", "carat_block", "nonlinearity_vs_M3"}
assert set(J5) == {"carat block (spline + lc x cut) vs grades only", "lc x cut terms (M5 vs M4)", "curve vs straight line in log carat (M4 vs M3)",
                   "cut block (dummies and lc x cut)", "color block", "clarity block"}
assert set(W5) == {"spline", "cut", "color", "clarity", "lc x cut"}
assert abs(J4["all_slopes"]["F"] / OF["M4"]["F"] - 1) < 1e-9                                   # = F tổng thể của M4
assert abs(J4["nonlinearity_vs_M3"]["F"] / NT["M3 in M4"]["F"] - 1) < 1e-9                    # = M3 ⊂ M4
assert abs(J5["curve vs straight line in log carat (M4 vs M3)"]["F"] / NT["M3 in M4"]["F"] - 1) < 1e-9   # cũng là M3 ⊂ M4
assert abs(J5["lc x cut terms (M5 vs M4)"]["F"] / NT["M4 in M5"]["F"] - 1) < 1e-9             # = M4 ⊂ M5
assert abs(W5["lc x cut"]["wald"] / NT["M4 in M5"]["wald_hc3"] - 1) < 1e-9                    # = W của M4 ⊂ M5
df5 = R[5]["fit"]["df_resid"]                                                               # F riêng phần của M5: bậc tự do thứ hai của M5
FROWS = [(4, r"Khối spline của $\log(\texttt{carat})$", J4["carat_block"]["F"], J4["carat_block"]["df_num"], J4["carat_block"]["df_den"], J4["carat_block"]["p_value"])]
FROWS += [(5, lab, J5[k]["F"], J5[k]["extra_params"], df5, J5[k]["p_value"]) for k, lab in (
    ("carat block (spline + lc x cut) vs grades only", r"Khối carat (spline và các tích $\ell\times\texttt{cut}$)"),
    ("cut block (dummies and lc x cut)", r"Khối \texttt{cut} (biến giả và các tích $\ell\times\texttt{cut}$)"),
    ("color block", r"Khối \texttt{color}"), ("clarity block", r"Khối \texttt{clarity}"))]
WROWS = [(5, lab, W5[k]["wald"], W5[k]["df"], W5[k]["p_value"]) for k, lab in (
    ("spline", r"Khối spline"), ("cut", r"Khối \texttt{cut} (biến giả)"), ("color", r"Khối \texttt{color}"), ("clarity", r"Khối \texttt{clarity}"))]
assert all(r[-1] < 1e-16 for r in FROWS + WROWS)
brows = [r"\multicolumn{5}{@{}l}{\textit{Kiểm định F}} \\"]
brows += [f"M{m}: {lab} & {fmt(F_, 1)} & {fmt(d1)} & {fmt(d2)} & {pfmt(p_)} \\\\" for m, lab, F_, d1, d2, p_ in FROWS]
brows += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{Kiểm định Wald dùng HC3, so với $\chi^2$ với $df_1$ bậc tự do}} \\"]
brows += [f"M{m}: {lab} & {fmt(w_, 1)} & {fmt(d1)} & -- & {pfmt(p_)} \\\\" for m, lab, w_, d1, p_ in WROWS]
(GEN / "block_tests.tex").write_text(table(
    r"\textwidth", "X r r r r", r"\textbf{Mô hình: khối hệ số} & \textbf{$F$ hoặc $W$} & \textbf{$df_1$} & \textbf{$df_2$} & \textbf{p-value}", brows),
    encoding="utf-8", newline="\n")
SEL = {(s["direction"], s["move"]): s for s in E["selection"]["steps"]}
assert [s["move"] for s in E["selection"]["steps"] if s["direction"] == "forward" and s["decision"] == "taken"] == ["+carat", "+clarity", "+color", "+cut"]
assert [s["move"] for s in E["selection"]["steps"] if s["direction"] == "backward" and s["decision"] == "taken"] == ["-table", "-depth"]
num("selDepthF", SEL[("forward", "+depth")]["F"], 2); num("selDepthP", SEL[("forward", "+depth")]["p"], 2)
num("selTableF", SEL[("backward", "-table")]["F"], 2); num("selTableP", SEL[("backward", "-table")]["p"], 2)
INF = E["influence"]
assert INF["same_sign"] and all(INF["grade_levels_in_order"].values())     # văn bản: không hệ số nào đổi dấu, thứ tự các mức giữ nguyên
dmax = max((INF["summary"][f"M{i}"]["max_cook"], i) for i in range(2, 6))
num("inflMaxD", dmax[0], 3); put("inflMaxDModel", f"M{dmax[1]}")
num("inflShareMin", min(INF["summary"][f"M{i}"]["pct_cook_above_4_over_n"] for i in range(2, 6)), 1)
num("inflShareMax", max(INF["summary"][f"M{i}"]["pct_cook_above_4_over_n"] for i in range(2, 6)), 1)
num("inflFourOverN", 4 / N_TRAIN * 1e5, 1)                                    # 4/n, đơn vị 10^-5
shift = {i: INF["shift_summary"][f"M{i}"] for i in range(2, 6)}
ppmax = max((shift[i]["largest_abs_change_pct_points"], i) for i in (3, 4, 5))
num("inflPPMax", ppmax[0], 1); put("inflPPModel", f"M{ppmax[1]}")
assert shift[ppmax[1]]["term_largest_change_pct_points"].replace("[", "_").rstrip("]") == "clarity_IF"
el3 = next(r for r in INF["coefficient_shifts"] if r["model"] == "M3" and r["term"] == "log_carat")
assert abs(el3["estimate"] - R[3]["coefficients"]["log_carat"]["estimate"]) < 1e-9
num("inflElastFull", el3["estimate"], 3); num("inflElastDrop", el3["without_flagged"], 3); num("inflElastSE", el3["change_in_hc3_se"], 1)
IND = E["independence"]
cl = IND["clusters"]
num("indCells", cl["cells"]); num("indShared", cl["rows_in_shared_cells_pct"], 1); num("indLargest", cl["largest_cell"])
num("indRatioMedThree", cl["M3"]["ratio_median"], 2); num("indRatioMedFive", cl["M5"]["ratio_median"], 2)
num("indRatioMax", max(cl["M3"]["ratio_max"], cl["M5"]["ratio_max"]), 2)
num("indWeakT", cl["M5"]["weakest_abs_t_cluster"], 2); num("indWeakTHC", cl["M5"]["weakest_abs_t_hc3"], 2)
assert cl["M5"]["weakest_term"] == "lc x cut[Premium]" and cl["M3"]["terms_abs_t_cluster_below_1.96"] == cl["M5"]["terms_abs_t_cluster_below_1.96"] == 0
ro = IND["row_order"]["raw file"]
num("indSortedPct", ro["adjacent_pairs_nondecreasing_pct"], 1)
num("indDwFile", IND["durbin_watson_m3"]["file order"], 2); num("indDwRandom", IND["durbin_watson_m3"]["random order"], 2)
CAL = E["calibration"]["ratio_by_decile"]
for i in range(2, 6):
    num(f"calPredMin{W[i]}", min(CAL[f"M{i} by predicted"]), 3); num(f"calPredMax{W[i]}", max(CAL[f"M{i} by predicted"]), 3)
    num(f"calActFirst{W[i]}", CAL[f"M{i} by actual"][0], 3); num(f"calActLast{W[i]}", CAL[f"M{i} by actual"][-1], 3)
sim = CAL["calibrated M5 (simulated) by actual"]
num("calSimFirst", sim[0], 3); num("calSimLast", sim[-1], 3)
num("calSimPredMin", min(CAL["calibrated M5 (simulated) by predicted"]), 3); num("calSimPredMax", max(CAL["calibrated M5 (simulated) by predicted"]), 3)
RS = E["residuals"]["summary"]
for i in range(2, 6):
    num(f"resGroupMin{W[i]}", RS[f"M{i}"]["group mean min"], 3); num(f"resGroupMax{W[i]}", RS[f"M{i}"]["group mean max"], 3)
gcov = {(g["group"], g["level"]): g for g in GROUPS}
for (grp, lvl), word in ((("clarity", "I1"), "IOne"), (("cut", "Fair"), "Fair"), (("color", "J"), "J"), (("clarity", "IF"), "IF"), (("clarity", "VVS1"), "VVSOne"), (("color", "D"), "D")):
    g = gcov[(grp, lvl)]
    num(f"covGroupN{word}", g["n"]); num(f"covGroupMin{word}", min(g[f"M{i}"] for i in range(2, 6)), 1); num(f"covGroupMax{word}", max(g[f"M{i}"] for i in range(2, 6)), 1)
num("covGroupIOneFive", gcov[("clarity", "I1")]["M5"], 1)
g = gcov[("clarity", "SI2")]                                       # SI2: under-covered by M3 to M5 only
num("covSITwoMin", min(g[f"M{i}"] for i in range(3, 6)), 1); num("covSITwoMax", max(g[f"M{i}"] for i in range(3, 6)), 1)
assert g["M2"] > max(g[f"M{i}"] for i in range(3, 6)), "the text says SI2 is under-covered by M3 to M5"
DM = E["delta_method_m5"]["premium_vs_very_good_1ct"]
assert (DM["cut"], DM["versus"], DM["carat"]) == ("Premium", "Very Good", 1.0)
for k, word in (("rel_pct", "Rel"), ("rel_low", "RelLo"), ("rel_high", "RelHi"), ("pp", "PP"), ("pp_low", "PPLo"), ("pp_high", "PPHi")):
    num(f"dm{word}", DM[k], 2)
assert all(E["delta_method_m5"]["report_claims"].values())                  # các phát biểu về Bảng cut x carat đều đúng

# báo lệnh chỉ có ở một số mô hình trong M2..M5
partial = {s: [i for i in range(2, 6) if s in have[i]] for s in sorted(set().union(*have.values()))}
partial = {s: v for s, v in partial.items() if len(v) < 4}
print(f"{len(set(M) - set(_old))} lệnh mới. Lệnh không có ở cả M2..M5 (hậu tố: các mô hình có):")
for s, v in partial.items(): print(f"  {s}: M{', M'.join(map(str, v))}")
print("M2 R2 của log giá trên tập kiểm tra không có trong JSON: tính từ RMSE_log và phương sai log giá (đã kiểm với M3-M5)")


(GEN / "numbers.tex").write_text("% Tự sinh bởi make_figures.py. Không sửa tay.\n\\newcommand{\\mn}{\\ifmmode-\\else\u2212\\fi}  % dấu trừ dùng được cả trong và ngoài công thức\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8", newline="\n")
print(f"{len(M)} số liệu, {len(list(FIG.glob('*.png')))} hình, {len(list(GEN.glob('*.tex'))) - 1} bảng")
