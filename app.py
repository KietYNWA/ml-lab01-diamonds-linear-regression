"""Streamlit interface for the five fitted diamond-price models."""
import base64
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import SplineTransformer

import common


MODELS = {
    "M1": "OLS trên giá gốc",
    "M2": "Log giá, mã hạng thứ bậc",
    "M3": "Log giá, biến giả theo hạng",
    "M4": "Spline theo log carat",
    "M5": "Spline và tương tác với hạng cắt",
}
GRADES = {"cut": "Hạng cắt", "color": "Màu", "clarity": "Độ tinh khiết"}
METRICS = {"MAE": "MAE (USD)", "RMSE": "RMSE (USD)", "R2": "R²", "MAPE": "MAPE (%)"}
RESULTS = Path(__file__).resolve().parent / "models" / "results"
TEAL = "#176B66"
COPPER = "#B45D33"
MIN_GROUP = 30
ASSETS = Path(__file__).resolve().parent / "assets"


@st.cache_data
def load_train():
    return common.load_train()[[*common.FEATURES, "price"]]


@st.cache_resource
def load_models():
    results = {name: json.loads((RESULTS / f"{name.lower()}.json").read_text(encoding="utf-8"))
               for name in MODELS}
    log_carat = np.log(load_train()["carat"].to_numpy())
    center = log_carat.mean()
    # M4 and M5 share the same training split and spline specification. Recover
    # the basis from carat alone and apply each notebook's published coefficients.
    spline = SplineTransformer(n_knots=30, degree=3, knots="quantile", include_bias=False,
                               extrapolation="linear").fit((log_carat - center)[:, None])
    return results, joblib.load(RESULTS / "m3.joblib"), center, spline


def predict(model, frame, models):
    """Return USD, retaining M1's raw OLS prediction even if it is negative."""
    results, m3, center, spline = models
    if model == "M3":
        return common.predict_usd(m3, frame)
    result = results[model]
    beta = {key: row["estimate"] for key, row in result["coefficients"].items()}
    carat = frame["carat"].to_numpy(dtype=float)
    log_carat = np.log(carat) - center
    if model in ("M1", "M2"):
        fitted = beta["intercept"] + (beta["carat"] * carat if model == "M1"
                                      else beta["log_carat"] * log_carat)
        for grade, levels in common.LEVELS.items():
            fitted += beta[grade] * pd.Categorical(frame[grade], categories=levels).codes
        return fitted if model == "M1" else np.exp(fitted) * result["smearing"]["duan"]

    basis = spline.transform(log_carat[:, None])
    spline_names = [f"spline_{i:02d}" if model == "M4" else f"spline_{i}"
                    for i in range(1, basis.shape[1] + 1)]
    fitted = beta["intercept"] + basis @ np.array([beta[key] for key in spline_names])
    for grade, levels in common.LEVELS.items():
        for level in levels[1:]:
            mask = (frame[grade] == level).to_numpy()
            key = f"{grade}_{level}" if model == "M4" else f"{grade}[{level}]"
            fitted[mask] += beta[key]
            if model == "M5" and grade == "cut":
                fitted[mask] += beta[f"lc x cut[{level}]"] * log_carat[mask]
    smear = result["smearing_factor"] if model == "M4" else result["smearing"]
    return np.exp(fitted) * smear


@st.cache_data
def interval_bands(model, _models):
    """Edges of five bands of predicted price and the 2.5% and 97.5% log residual in each band.

    Same method as the M5 notebook (notebook 02, section 13). One pair of quantiles for all stones
    covers only 90.7% of the dearest decile, five bands keep every decile between 93.6% and 96.2%.
    """
    train = load_train()
    predicted = np.log(predict(model, train[common.FEATURES], _models))
    residual = np.log(train["price"].to_numpy(dtype=float)) - predicted
    edges = np.quantile(predicted, np.linspace(0, 1, 6))[1:-1]
    band = np.digitize(predicted, edges)
    return edges, np.array([np.quantile(residual[band == k], [0.025, 0.975]) for k in range(5)])


def predict_interval(price, bands):
    """95% prediction interval (low, high) in USD around predicted prices."""
    edges, quantiles = bands
    price = np.asarray(price, dtype=float)
    pair = quantiles[np.digitize(np.log(price), edges)]
    return price * np.exp(pair[:, 0]), price * np.exp(pair[:, 1])


def fmt_number(value, decimals=0):
    """Same style as the chart axes and the table: comma for thousands, point for decimals."""
    return f"{value:,.{decimals}f}"


def render_header(train, results):
    photograph = base64.b64encode((ASSETS / "diamond-hero.webp").read_bytes()).decode("ascii")
    st.html(f"""
        <header class="lab-cover">
          <div class="lab-cover-copy">
            <p class="lab-kicker">Lab 01 <span>/</span> Hồi quy tuyến tính</p>
            <h1>Định giá <em>kim cương</em></h1>
            <p class="lab-intro">Khám phá mối liên hệ giữa trọng lượng, phẩm cấp và
            giá của một viên kim cương.</p>
            <dl class="lab-stats">
              <div><dt>Viên huấn luyện</dt><dd>{fmt_number(len(train))}</dd></div>
              <div><dt>Mô hình hồi quy</dt><dd>{len(results)}</dd></div>
              <div><dt>MAE của M4 · CV</dt><dd>{fmt_number(results["M4"]["cv"]["MAE"]["mean"], 2)} <small>USD</small></dd></div>
            </dl>
          </div>
          <img src="data:image/webp;base64,{photograph}" alt="" />
        </header>
    """)


def show_chart(chart, height):
    chart = (chart.properties(height=height, background="transparent")
             .configure_view(stroke=None)
             .configure_axis(domain=False, ticks=False, labelPadding=7, titlePadding=12,
                             labelColor="#435954", titleColor="#374E48", titleFontWeight="normal",
                             gridColor="#DFE5DF", gridDash=[3, 4], labelFontSize=12))
    st.altair_chart(chart, width="stretch", theme=None)


def prediction_tab(train, models):
    controls, result_panel = st.columns([0.9, 1.45], gap="medium")
    with controls.container(key="stone_inputs", border=True):
        st.subheader("Thông số viên đá")
        model = st.selectbox("Mô hình", list(MODELS), index=3,
                             format_func=lambda key: f"{key} · {MODELS[key]}")
        bounds = train.carat.agg(["min", "max"])
        carat = st.number_input("Trọng lượng (carat)", min_value=float(bounds["min"]),
                                max_value=float(bounds["max"]), value=1.0, step=0.01)
        defaults = {"cut": "Very Good", "color": "G", "clarity": "VS2"}
        grades = {}
        for key, label in GRADES.items():
            levels = common.LEVELS[key]
            grades[key] = st.selectbox(f"{label} ({key})", levels, index=levels.index(defaults[key]))

    with result_panel.container(key="valuation", border=True):
        same_grades = train.loc[(train[list(grades)] == pd.Series(grades)).all(axis=1), "carat"]
        # Keep the common observed range legible and always include the selected stone.
        reference = same_grades if len(same_grades) >= 2 else train.carat
        low, high = reference.quantile([0.01, 0.99])
        grid = np.unique(np.r_[np.linspace(min(carat, low), max(carat, high), 121), carat])
        frame = pd.DataFrame({"carat": grid, **grades})
        frame["price"] = predict(model, frame, models)
        has_interval = model != "M1"          # M1 predicts raw price, which can be negative
        if has_interval:
            frame["low"], frame["high"] = predict_interval(frame["price"], interval_bands(model, models))
        point = frame[frame.carat == carat]
        price = point.price.iloc[0]
        with st.container(key="price_ticket"):
            st.metric(f"Giá dự đoán · {model}", f"{fmt_number(price, 2)} USD")
            st.caption(f"{fmt_number(carat, 2)} ct  ·  {grades['cut']}  ·  {grades['color']}  ·  {grades['clarity']}")
            if has_interval:
                st.caption(f"Khoảng dự đoán 95%: {fmt_number(point.low.iloc[0], 2)} đến {fmt_number(point.high.iloc[0], 2)} USD")
        if price < 0:
            st.warning("M1 cho giá âm với tổ hợp này. Đây là một hạn chế của hồi quy trên giá gốc.")
        if same_grades.empty:
            st.caption("Tổ hợp ba hạng này chưa xuất hiện trong tập huấn luyện.")
        elif not same_grades.min() <= carat <= same_grades.max():
            st.caption("Trọng lượng đã chọn nằm ngoài khoảng quan sát của tổ hợp ba hạng này.")
        st.subheader("Đường giá theo carat")
        base = alt.Chart(frame).encode(
            x=alt.X("carat:Q", title="Trọng lượng (carat)", scale=alt.Scale(zero=False)),
            y=alt.Y("price:Q", title="Giá dự đoán (USD)", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("carat:Q", title="Carat", format=".2f"),
                     alt.Tooltip("price:Q", title="Giá (USD)", format=",.2f")])
        line = base.mark_line(color=TEAL, strokeWidth=3)
        ribbon = (base.mark_area(color=TEAL, opacity=0.14).encode(
            y=alt.Y("low:Q", title="Giá dự đoán (USD)", scale=alt.Scale(zero=False)), y2="high:Q")
                  if has_interval else None)
        selected = base.transform_filter(alt.datum.carat == carat).mark_point(
            filled=True, color=COPPER, size=100, stroke="white", strokeWidth=1)
        rule = alt.Chart(point).mark_rule(color=COPPER, strokeDash=[4, 4], opacity=0.55).encode(x="carat:Q")
        show_chart((ribbon + rule + line + selected) if has_interval else (rule + line + selected), 210)
        st.caption(f"Giữ cố định hạng cắt {grades['cut']}, màu {grades['color']} và độ tinh khiết {grades['clarity']}."
                   + (" Vùng tô là khoảng dự đoán 95% của một viên đơn lẻ." if has_interval
                      else " M1 không có khoảng dự đoán."))


@st.cache_data
def exploration_data():
    train = load_train()
    counts, edges = np.histogram(train.price, bins=40)
    hist = pd.DataFrame({"low": edges[:-1], "high": edges[1:], "count": counts})
    bins = np.floor(train.carat * 10 + 1e-9).astype(int)
    groups = train.groupby(bins)
    trend = groups.agg(carat=("carat", "median"), median=("price", "median"), count=("price", "size"))
    trend["q25"] = groups.price.quantile(0.25)
    trend["q75"] = groups.price.quantile(0.75)
    # Groups below MIN_GROUP stones give unstable medians (all of them lie above 2.5 ct).
    return hist, trend[trend["count"] >= MIN_GROUP].reset_index(drop=True)


def explore_tab(train):
    st.subheader("Giá quan sát trên tập huấn luyện")
    hist, trend = exploration_data()
    left, right = st.columns(2, gap="large")
    with left.container(border=True, key="distribution_panel"):
        st.markdown("**Phân phối giá**")
        chart = alt.Chart(hist).mark_bar(color=TEAL, opacity=0.85).encode(
            x=alt.X("low:Q", bin="binned", title="Giá (USD)"), x2="high:Q",
            y=alt.Y("count:Q", title="Số viên"),
            tooltip=[alt.Tooltip("low:Q", title="Từ USD", format=",.0f"),
                     alt.Tooltip("high:Q", title="Đến USD", format=",.0f"),
                     alt.Tooltip("count:Q", title="Số viên")])
        show_chart(chart, 225)
    with right.container(border=True, key="weight_panel"):
        st.markdown("**Giá theo trọng lượng**")
        base = alt.Chart(trend).encode(x=alt.X("carat:Q", title="Trọng lượng (carat)"))
        band = base.mark_area(color=TEAL, opacity=0.17).encode(y=alt.Y("q25:Q", title="Giá (USD)"), y2="q75:Q")
        line = base.mark_line(color=TEAL, point=True).encode(y="median:Q", tooltip=[
            alt.Tooltip("carat:Q", title="Carat", format=".2f"),
            alt.Tooltip("median:Q", title="Trung vị (USD)", format=",.0f"),
            alt.Tooltip("count:Q", title="Số viên")])
        show_chart(band + line, 225)
        st.caption(f"Mỗi nhóm rộng 0.1 carat và chỉ hiển thị nhóm có ít nhất {MIN_GROUP} viên. "
                   "Đường biểu diễn trung vị, vùng tô chứa 50% giá ở giữa.")
    with st.container(border=True, key="grade_panel"):
        grade_chart(train)


def grade_chart(train):
    st.subheader("Giá trung vị theo hạng")
    grade = st.radio("Thuộc tính", list(GRADES), format_func=GRADES.get, horizontal=True)
    summary = train.groupby(grade).price.agg(median="median", count="size").reset_index()
    bars = alt.Chart(summary).mark_bar(color=COPPER, cornerRadiusEnd=3).encode(
        x=alt.X(f"{grade}:N", title=GRADES[grade], sort=common.LEVELS[grade]),
        y=alt.Y("median:Q", title="Giá trung vị (USD)"),
        tooltip=[alt.Tooltip(f"{grade}:N", title=GRADES[grade]),
                 alt.Tooltip("median:Q", title="Trung vị (USD)", format=",.0f"),
                 alt.Tooltip("count:Q", title="Số viên")])
    show_chart(bars, 205)
    st.caption("Các viên trong cùng một cột có thể khác nhau về trọng lượng và hai thuộc tính còn lại.")


def comparison_tab(results):
    st.subheader("Sai số của năm mô hình")
    split = st.radio("Nguồn kết quả", ["Tập test", "Kiểm định chéo (5 fold)"], horizontal=True)
    test = split == "Tập test"
    size = results["M1"]["n_test" if test else "n_train"]
    st.caption(f"{fmt_number(size)} viên · " + ("Kết quả test đã lưu trong notebook của từng mô hình."
               if test else "Trung bình của 5 fold trên tập huấn luyện."))
    rows = []
    for name, description in MODELS.items():
        r = results[name]
        row = {"Mô hình": name, "Đặc tả": description}
        for key, label in METRICS.items():
            row[label] = r["test"][key] if test else r["cv"][key]["mean"]
        rows.append(row)
    formats = {label: st.column_config.NumberColumn(format="%.4f" if key == "R2" else "%.2f")
               for key, label in METRICS.items()}
    table = pd.DataFrame(rows)
    plot_panel, table_panel = st.columns([0.85, 1.65], gap="medium")
    with plot_panel.container(border=True, key="mae_panel"):
        st.markdown("**Sai số tuyệt đối trung bình**")
        bars = alt.Chart(table).mark_bar(color=TEAL, cornerRadiusEnd=3, size=18).encode(
            y=alt.Y("Mô hình:N", title=None, sort=list(MODELS)),
            x=alt.X("MAE (USD):Q", title="MAE (USD)"),
            tooltip=["Mô hình:N", alt.Tooltip("MAE (USD):Q", format=",.2f")])
        show_chart(bars, 180)
    with table_panel.container(border=True, key="score_panel"):
        st.markdown("**Bảng độ đo**")
        st.dataframe(table, hide_index=True, column_config=formats, width="stretch")
    st.caption("MAE và RMSE đo sai số bằng USD, MAPE đo bằng phần trăm. Ba giá trị này càng thấp càng tốt. R² càng gần 1 thì mô hình giải thích được càng nhiều biến thiên của giá.")


def main():
    st.set_page_config(page_title="Giá kim cương · Lab 01", layout="wide")
    st.html(ASSETS / "editorial.css")
    train = load_train()
    models = load_models()
    render_header(train, models[0])
    predict_tab, explore, compare = st.tabs(["Dự đoán", "Khám phá", "So sánh mô hình"])
    with predict_tab:
        prediction_tab(train, models)
    with explore:
        explore_tab(train)
    with compare:
        comparison_tab(models[0])


if __name__ == "__main__":
    main()
