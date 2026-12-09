"""Streamlit interface for the five fitted diamond-price models.

A link can open the Predict tab on a given stone, for example
http://localhost:8501/?model=M2&carat=1.5&cut=Ideal&color=E&clarity=VS1&sweep=color
(the parameters are described in start_inputs).
"""
import base64
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import SplineTransformer

import common


MODELS = {
    "M1": "OLS on raw price",
    "M2": "Log price, ordinal grade codes",
    "M3": "Log price, grade dummies",
    "M4": "Spline in log carat",
    "M5": "Spline with a cut interaction",
}
GRADES = {"cut": "Cut", "color": "Color", "clarity": "Clarity"}
METRICS = {"MAE": "MAE (USD)", "RMSE": "RMSE (USD)", "R2": "R²", "MAPE": "MAPE (%)"}
RESULTS = Path(__file__).resolve().parent / "models" / "results"
EXTRAS = RESULTS / "extras.json"      # optional, written by models/evaluation_extras.ipynb
TEAL = "#176B66"
COPPER = "#B45D33"
MIN_GROUP = 30
ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_STONE = {"carat": 1.0, "cut": "Very Good", "color": "G", "clarity": "VS2"}
DEFAULT_MODEL = "M4"
SWEEPS = ["carat", *GRADES]           # options of the "Varying input" box
CUSTOM = "Custom"
# Each combination of three grades occurs at least MIN_GROUP times in the training part (a test checks it).
PRESETS = {
    "Common small stone · 0.30 ct": {"carat": 0.30, "cut": "Ideal", "color": "E", "clarity": "VS2"},
    "Budget stone · 0.50 ct": {"carat": 0.50, "cut": "Very Good", "color": "H", "clarity": "SI1"},
    "Poor cut · 0.90 ct": {"carat": 0.90, "cut": "Fair", "color": "G", "clarity": "SI2"},
    "Engagement ring · 1.00 ct": {"carat": 1.00, "cut": "Ideal", "color": "G", "clarity": "VS1"},
    "Large stone, middle grades · 2.01 ct": {"carat": 2.01, "cut": "Premium", "color": "I", "clarity": "SI2"},
}
PREMIUM = "Price change (%)"
NEGATIVE_STONE = "M1 gives a negative price for this stone. This is a limit of regression on raw price."
NEGATIVE_SWEEP = ("M1 gives a negative price at some levels in the chart below. "
                  "This is a limit of regression on raw price.")
# Last sentence of the extrapolation warning, by the kind of reason (see extrapolation_reasons)
MEANING = {
    "stones": "The training part has no stones there, so these numbers rest only on the form of the model.",
    "price": "No training stone has a price there, so these numbers rest only on the form of the model.",
    "interval": ("No training stone has a price there, so this end of the interval rests only on the form "
                 "of the model."),
}
DUMMY = re.compile(r"^(cut|color|clarity)(_|\[)")   # cut_Good (M3, M4) or cut[Good] (M5), not "lc x cut[...]"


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
    """Return USD, retaining M1's raw OLS prediction even if it is negative.

    Raises ValueError if a grade holds a level that is not in common.LEVELS. Without the check the
    models would treat such a stone differently: M1 and M2 as grade code -1, M3 with an error, and
    M4 and M5 as the lowest level.
    """
    for grade, levels in common.LEVELS.items():
        unknown = ~frame[grade].isin(levels)             # also missing values
        if unknown.any():
            found = sorted(set(frame.loc[unknown, grade].astype(str)))
            raise ValueError(f"{grade} must be one of {levels}, got {found}")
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


def interval_coverage(path=None):
    """Measured coverage of the 95% interval on the test part: {model: share of test stones whose price lies
    inside their own interval}, from key interval_coverage_test of models/results/extras.json, written by
    models/evaluation_extras.ipynb. Only M2 to M5 with a share between 0 and 1 are kept. The file is optional:
    if it or the key is missing or unreadable, the result is empty and the app shows no coverage."""
    path = EXTRAS if path is None else path
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))["interval_coverage_test"]
        shares = {model: saved[model] for model in MODELS if model != "M1" and model in saved}
    except (OSError, ValueError, LookupError, TypeError):
        return {}
    return {model: float(share) for model, share in shares.items()
            if isinstance(share, (int, float)) and not isinstance(share, bool) and 0 <= share <= 1}


def level_coverage(path=None):
    """Measured coverage of the 95% interval on the test stones of each grade level: {(grade, level): (n, {model:
    share})}, n being the number of test stones of that level, from key interval_test_part.by_group of
    models/results/extras.json (in percent there), written by models/evaluation_extras.ipynb. Only the levels of
    common.LEVELS with n > 0 and the shares of M2 to M5 between 0 and 1 are kept (the key also has rows for all
    stones, carat bands and price bands). As for interval_coverage, a missing or unreadable file or key gives an
    empty result."""
    path = EXTRAS if path is None else path
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))["interval_test_part"]["by_group"]
        rows = [row for row in rows if isinstance(row, dict)]
    except (OSError, ValueError, LookupError, TypeError):
        return {}
    coverage = {}
    for row in rows:
        grade, level, n = row.get("group"), row.get("level"), row.get("n")
        if not (isinstance(grade, str) and grade in GRADES and level in common.LEVELS[grade]
                and type(n) is int and n > 0):
            continue
        shares = {model: float(row[model]) / 100 for model in MODELS if model != "M1" and model in row
                  and isinstance(row[model], (int, float)) and not isinstance(row[model], bool)
                  and 0 <= row[model] <= 100}
        if shares:
            coverage[(grade, level)] = (n, shares)
    return coverage


def under_covered(share, n):
    """True if a coverage `share` measured on n test stones lies more than two binomial standard errors,
    2·√(0.95·0.05/n), below 95% (the rule of models/evaluation_extras.ipynb, section 8.2)."""
    return 0.95 - share > 2 * np.sqrt(0.95 * 0.05 / n)


def under_covered_levels(model, stone, coverage):
    """The cut, color and clarity levels of `stone` whose measured coverage with `model` is under_covered(), as
    (share, grade, level), lowest share first. `coverage` is level_coverage(); M1 has no interval, so none."""
    found = []
    for grade in GRADES:
        n, shares = coverage.get((grade, stone[grade]), (0, {}))
        if model in shares and under_covered(shares[model], n):
            found.append((shares[model], grade, stone[grade]))
    return sorted(found)


def join_words(items):
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def narrow_interval_note(coverage):
    """Text of the Limits item of the About tab on under-covered grade levels (`coverage`: level_coverage()):
    first the levels that are under_covered() with every model M2 to M5, with the range of their shares, then
    those that are under-covered with some of the models only, each list in order of its lowest share. An empty
    string if no level is under-covered."""
    models = [model for model in MODELS if model != "M1"]
    every, some = [], []
    for (grade, level), (n, shares) in coverage.items():
        flagged = [model for model in shares if under_covered(shares[model], n)]
        if flagged == models:
            every.append((min(shares.values()), max(shares.values()), f"{grade} {level}"))
        elif flagged:
            some.append((min(shares[model] for model in flagged), f"{grade} {level} ({', '.join(flagged)})"))
    ranges = []
    for low, high, name in sorted(every):
        low, high = fmt_number(100 * low, 1), fmt_number(100 * high, 1)
        span = f"{low}%" if low == high else f"{low}% to {high}%" + ("" if ranges else ", depending on the model")
        ranges.append(f"{name} ({span})")
    groups = ([f"with every model M2 to M5 for {join_words(ranges)}"] if ranges else []) + (
        [f"with some models for {join_words([name for _, name in sorted(some)])}"] if some else [])
    if not groups:
        return ""
    return ("The 95% interval is too narrow for some grade levels: on the test part, the share of their stones "
            f"whose price lies inside it is more than two binomial standard errors below 95% {', and '.join(groups)}. "
            "When a level of the chosen stone is this far below 95% for the chosen model, the Predict tab gives "
            "its share next to the overall coverage.")


def fmt_number(value, decimals=0):
    """Same style as the chart axes and the table: comma for thousands, point for decimals."""
    return f"{value:,.{decimals}f}"


def sweep_frame(variable, stone, train):
    """Model inputs where `variable` runs over its range (carat) or its levels (a grade) and the
    other three inputs stay at `stone`. Column `value` repeats the varying input."""
    if variable == "carat":
        grades = {key: stone[key] for key in GRADES}
        same_grades = train.loc[(train[list(grades)] == pd.Series(grades)).all(axis=1), "carat"]
        # Keep the common observed range legible and always include the selected stone.
        reference = same_grades if len(same_grades) >= 2 else train.carat
        low, high = reference.quantile([0.01, 0.99])
        carat = stone["carat"]
        values = np.unique(np.r_[np.linspace(min(carat, low), max(carat, high), 121), carat])
    else:
        values = common.LEVELS[variable]
    frame = pd.DataFrame({**stone, variable: values})[common.FEATURES]
    frame.insert(0, "value", frame[variable])
    return frame


def extrapolation_reasons(stone, price, interval, train):
    """Where the prediction for `stone` leaves the training part, as (kind, sentence) pairs (an empty list if
    it does not). Kind "stones": its carat lies outside the carat range of the training stones with the same
    three grades, or no training stone has them. Kind "price": its predicted price leaves the range of
    training prices, 326 to 18,823 USD. Kind "interval": the predicted price is inside that range, but one
    end of its 95% interval (low, high; None for M1) is not."""
    reasons = []
    grades = {key: stone[key] for key in GRADES}
    same_grades = train.loc[(train[list(grades)] == pd.Series(grades)).all(axis=1), "carat"]
    if same_grades.empty:
        reasons.append(("stones", "This combination of three grades does not occur in the training set."))
    elif not same_grades.min() <= stone["carat"] <= same_grades.max():
        reasons.append(("stones", "The chosen weight lies outside the observed range for this combination of three "
                        f"grades ({fmt_number(same_grades.min(), 2)} to {fmt_number(same_grades.max(), 2)} ct)."))
    lowest, highest = train["price"].min(), train["price"].max()
    prices = f"the range of training prices ({fmt_number(lowest)} to {fmt_number(highest)} USD)"
    if not lowest <= price <= highest:
        reasons.append(("price", f"The predicted price lies {'below' if price < lowest else 'above'} {prices}."))
    elif interval is not None and interval[0] < lowest:
        reasons.append(("interval", f"The lower end of the 95% prediction interval lies below {prices}."))
    elif interval is not None and interval[1] > highest:
        reasons.append(("interval", f"The upper end of the 95% prediction interval lies above {prices}."))
    return reasons


def extrapolation_notes(stone, price, interval, train):
    """The sentences of extrapolation_reasons(), without their kinds."""
    return [sentence for _, sentence in extrapolation_reasons(stone, price, interval, train)]


def extrapolation_warning(reasons):
    """The warning for a non-empty list of extrapolation_reasons(): the sentences, then what they mean. A
    reason of kind "stones" means that the training part has no such stones at all, so its last sentence
    wins; with price reasons only, such stones exist, but none of them has that price."""
    kinds = {kind for kind, _ in reasons}
    meaning = MEANING[next(kind for kind in MEANING if kind in kinds)]
    return f"**Extrapolation.** {' '.join(sentence for _, sentence in reasons)} {meaning}"


def coefficient_table(result):
    """One row per term of a saved model, without the spline terms (each is the weight of one basis
    function of log carat and means nothing alone). Grade dummies also get the price change in percent
    against the lowest level, 100*(exp(b)-1)."""
    table = pd.DataFrame([
        {"Term": term, "Coefficient": row["estimate"], "Std. error": row["std_error"], "t": row["t"],
         "p": row["p_value"], "95% CI low": row["ci95"][0], "95% CI high": row["ci95"][1],
         "HC3 std. error": row["std_error_hc3"]}
        for term, row in result["coefficients"].items() if not term.startswith("spline_")])
    dummy = table["Term"].str.match(DUMMY)
    if dummy.any():
        table[PREMIUM] = np.where(dummy, 100 * np.expm1(table["Coefficient"]), np.nan)
    return table


def all_models_frame(stone, selected, models):
    """One row per model for the same stone: Selected ("●" or ""), Model, Specification,
    Predicted price (USD), 95% interval low and high (NaN for M1, which has no interval), Test MAE (USD)."""
    frame = pd.DataFrame([stone])[common.FEATURES]
    rows = []
    for name, description in MODELS.items():
        price = predict(name, frame, models)
        low, high = ((np.nan,), (np.nan,)) if name == "M1" else predict_interval(price, interval_bands(name, models))
        rows.append({"Selected": "●" if name == selected else "", "Model": name, "Specification": description,
                     "Predicted price (USD)": price[0], "95% interval low": low[0], "95% interval high": high[0],
                     "Test MAE (USD)": models[0][name]["test"]["MAE"]})
    return pd.DataFrame(rows)


def effects_frame(model, stone, models, train):
    """One row per input: input, reference (label of the reference value) and change_usd, the predicted
    price of `stone` minus that of the same stone with only this input set to its reference
    (carat: training median, a grade: its lowest level)."""
    references = {"carat": float(train["carat"].median()),
                  **{grade: levels[0] for grade, levels in common.LEVELS.items()}}
    frame = pd.DataFrame([stone] + [{**stone, key: value} for key, value in references.items()])[common.FEATURES]
    price = predict(model, frame, models)
    return pd.DataFrame({
        "input": list(references),
        "reference": [f"{fmt_number(value, 2)} ct" if key == "carat" else value for key, value in references.items()],
        "change_usd": price[0] - price[1:]})


def text_column(values, decimals, missing):
    """Numbers as text through fmt_number, so a missing value shows `missing` and not "None"."""
    return values.map(lambda v: missing if pd.isna(v) else fmt_number(v, decimals))


def render_header(train, results):
    photograph = base64.b64encode((ASSETS / "diamond-hero.webp").read_bytes()).decode("ascii")
    st.html(f"""
        <header class="lab-cover">
          <div class="lab-cover-copy">
            <p class="lab-kicker">Lab 01 <span>/</span> Linear regression</p>
            <h1>Diamond <em>pricing</em></h1>
            <p class="lab-intro">Explore how the weight and grades of a diamond
            relate to its price.</p>
            <dl class="lab-stats">
              <div><dt>Training stones</dt><dd>{fmt_number(len(train))}</dd></div>
              <div><dt>Regression models</dt><dd>{len(results)}</dd></div>
              <div><dt>M4 MAE · CV</dt><dd>{fmt_number(results["M4"]["cv"]["MAE"]["mean"], 2)} <small>USD</small></dd></div>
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


def start_inputs(params, carat_range):
    """Values of the Predict inputs when a session starts: the defaults, replaced by each valid query
    parameter of the page address (`params`, e.g. st.query_params). Each parameter has the key of the
    input it sets:

        model    M1, M2, M3, M4 or M5
        carat    a number inside carat_range, the carat range of the training part, rounded to 0.01
        cut, color, clarity    a level of common.LEVELS, spelled as there (Very Good as Very+Good)
        sweep    the varying input of the chart: carat, cut, color or clarity

    A missing or invalid value leaves its input at the default, without a message.
    """
    start = {"model": DEFAULT_MODEL, **DEFAULT_STONE, "sweep": SWEEPS[0]}
    for key, options in {"model": list(MODELS), **common.LEVELS, "sweep": SWEEPS}.items():
        if params.get(key) in options:
            start[key] = params.get(key)
    try:
        carat = round(float(params.get("carat")), 2)
    except (TypeError, ValueError):     # missing or not a number
        carat = np.nan
    if carat_range[0] <= carat <= carat_range[1]:     # False for nan and inf
        start["carat"] = carat
    return start


def apply_preset():
    """Copy the chosen sample stone into the four input widgets."""
    st.session_state.update(PRESETS.get(st.session_state.preset, {}))


def prediction_tab(train, models):
    bounds = train.carat.agg(["min", "max"])
    carat_range = (float(bounds["min"]), float(bounds["max"]))
    # Only the first run of a session finds the inputs missing, so a link sets them once and the
    # user's later changes stay. The app never writes to the address.
    for key, value in start_inputs(st.query_params, carat_range).items():
        st.session_state.setdefault(key, value)
    to_custom = lambda: st.session_state.update(preset=CUSTOM)     # an edited preset is no longer that preset
    controls, result_panel = st.columns([0.9, 1.45], gap="medium")
    with controls.container(key="stone_inputs", border=True):
        st.subheader("Stone details")
        st.selectbox("Sample stone", [CUSTOM, *PRESETS], key="preset", on_change=apply_preset)
        model = st.selectbox("Model", list(MODELS), key="model",
                             format_func=lambda key: f"{key} · {MODELS[key]}")
        carat = st.number_input("Weight (carat)", min_value=carat_range[0],
                                max_value=carat_range[1], step=0.01, key="carat", on_change=to_custom)
        grades = {key: st.selectbox(label, common.LEVELS[key], key=key, on_change=to_custom)
                  for key, label in GRADES.items()}
    stone = {"carat": carat, **grades}

    with result_panel.container(key="valuation", border=True):
        summary = st.container()            # the price comes first on the page, before the chart choice
        variable = st.selectbox("Varying input", SWEEPS, key="sweep",
                                format_func=lambda key: "Weight (carat)" if key == "carat" else GRADES[key])
        frame = sweep_frame(variable, stone, train)
        frame["price"] = predict(model, frame, models)
        has_interval = model != "M1"          # M1 predicts raw price, which can be negative
        if has_interval:
            frame["low"], frame["high"] = predict_interval(frame["price"], interval_bands(model, models))
        point = frame[frame[variable] == stone[variable]]
        price = point.price.iloc[0]
        interval = (point.low.iloc[0], point.high.iloc[0]) if has_interval else None
        coverage = interval_coverage().get(model)
        with summary:
            with st.container(key="price_ticket"):
                st.metric(f"Predicted price · {model}", f"{fmt_number(price, 2)} USD")
                st.caption(f"{fmt_number(carat, 2)} ct  ·  {grades['cut']}  ·  {grades['color']}  ·  {grades['clarity']}")
                if has_interval:
                    low, high = (fmt_number(end, 2) for end in interval)
                    text = f"95% prediction interval from {low} to {high} USD"
                    if coverage is not None:            # measured in models/evaluation_extras.ipynb
                        text += f" · measured coverage over all test stones: {fmt_number(100 * coverage, 1)}%"
                        # and that of each level of this stone where the interval is too narrow for this model
                        for share, grade, level in under_covered_levels(model, stone, level_coverage()):
                            text += f" · {grade} {level} test stones: {fmt_number(100 * share, 1)}%"
                    st.caption(text)
            reasons = extrapolation_reasons(stone, price, interval, train)
            if price < 0:
                st.warning(NEGATIVE_STONE)
                if reasons:                 # the warning above comes first; the reasons stay as a note
                    st.caption(" ".join(sentence for _, sentence in reasons))
            else:
                if reasons:
                    st.warning(extrapolation_warning(reasons))
                if (frame.price < 0).any():
                    st.warning(NEGATIVE_SWEEP)
        if variable == "carat":
            carat_sweep_chart(frame, point, grades, has_interval)
        else:
            grade_sweep_chart(frame, variable, stone, has_interval)
    with st.container(key="all_models_panel", border=True):
        all_models_table(stone, model, models)
    with st.container(key="effects_panel", border=True):
        effects_chart(model, stone, models, train)


def all_models_table(stone, model, models):
    st.subheader("All models for this stone")
    table = all_models_frame(stone, model, models)
    usd = ["Predicted price (USD)", "95% interval low", "95% interval high", "Test MAE (USD)"]
    for column in usd:
        table[column] = text_column(table[column], 2, "")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={column: st.column_config.TextColumn(alignment="right") for column in usd})
    st.caption(f"The same stone priced by each model. ● marks the model chosen above ({model}). "
               "M1 has no interval, because its raw-price prediction can be negative. "
               "Test MAE is the mean absolute error of the model on the test part.")


def effects_chart(model, stone, models, train):
    st.subheader("What drives this price")
    effects = effects_frame(model, stone, models, train)
    effects["label"] = effects["input"].map(lambda key: "Weight (carat)" if key == "carat" else GRADES[key])
    effects["change"] = text_column(effects["change_usd"], 2, "")
    bars = alt.Chart(effects).mark_bar(cornerRadiusEnd=3, size=22).encode(
        y=alt.Y("label:N", title=None, sort=list(effects["label"])),
        x=alt.X("change_usd:Q", title=f"Change in predicted price, {model} (USD)"),
        color=alt.condition(alt.datum.change_usd >= 0, alt.value(TEAL), alt.value(COPPER)),
        tooltip=[alt.Tooltip("label:N", title="Input"), alt.Tooltip("reference:N", title="Reference"),
                 alt.Tooltip("change:N", title="Change (USD)")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#435954").encode(x="x:Q")
    show_chart(zero + bars, 190)
    references = ", ".join(f"{'weight' if key == 'carat' else GRADES[key].lower()} {reference}"
                           for key, reference in zip(effects["input"], effects["reference"]))
    st.caption(f"Each bar is the predicted price of this stone minus that of the same stone with one input "
               f"changed to its reference ({references}), the other three kept. Teal raises the price, copper lowers it. "
               "An input already at its reference shows 0. "
               + ("M1 adds the effects, so the bars add up to the price minus the price of the reference stone."
                  if model == "M1" else
                  f"{model} predicts log price, so the effects multiply and the bars need not add up to the price."))


def carat_sweep_chart(frame, point, grades, has_interval):
    carat = point.carat.iloc[0]
    st.subheader("Price curve by carat")
    base = alt.Chart(frame).encode(
        x=alt.X("carat:Q", title="Weight (carat)", scale=alt.Scale(zero=False)),
        y=alt.Y("price:Q", title="Predicted price (USD)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("carat:Q", title="Carat", format=".2f"),
                 alt.Tooltip("price:Q", title="Price (USD)", format=",.2f")])
    line = base.mark_line(color=TEAL, strokeWidth=3)
    ribbon = (base.mark_area(color=TEAL, opacity=0.14).encode(
        y=alt.Y("low:Q", title="Predicted price (USD)", scale=alt.Scale(zero=False)), y2="high:Q")
              if has_interval else None)
    selected = base.transform_filter(alt.datum.carat == carat).mark_point(
        filled=True, color=COPPER, size=100, stroke="white", strokeWidth=1)
    rule = alt.Chart(point).mark_rule(color=COPPER, strokeDash=[4, 4], opacity=0.55).encode(x="carat:Q")
    show_chart((ribbon + rule + line + selected) if has_interval else (rule + line + selected), 210)
    st.caption(f"Keeps cut {grades['cut']}, color {grades['color']} and clarity {grades['clarity']} fixed."
               + (" The shaded band is the 95% prediction interval for a single stone." if has_interval
                  else " M1 has no prediction interval."))


def grade_sweep_chart(frame, variable, stone, has_interval):
    label = GRADES[variable]
    st.subheader(f"Price by {label.lower()}")
    tooltip = [alt.Tooltip("value:N", title=label), alt.Tooltip("price:Q", title="Price (USD)", format=",.2f")]
    if has_interval:
        tooltip += [alt.Tooltip("low:Q", title="95% lower bound (USD)", format=",.2f"),
                    alt.Tooltip("high:Q", title="95% upper bound (USD)", format=",.2f")]
    base = alt.Chart(frame).encode(
        x=alt.X("value:N", title=label, sort=common.LEVELS[variable], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("price:Q", title="Predicted price (USD)", scale=alt.Scale(zero=False)), tooltip=tooltip)
    points = base.mark_point(filled=True, size=110, opacity=1, stroke="white", strokeWidth=1).encode(
        color=alt.condition(alt.datum.value == stone[variable], alt.value(COPPER), alt.value(TEAL)))
    bars = base.mark_rule(color=TEAL, strokeWidth=2, opacity=0.4).encode(
        y=alt.Y("low:Q", title="Predicted price (USD)", scale=alt.Scale(zero=False)), y2="high:Q")
    show_chart((bars + points) if has_interval else points, 210)
    fixed = [f"weight {fmt_number(stone['carat'], 2)} ct"] + [
        f"{GRADES[key].lower()} {stone[key]}" for key in GRADES if key != variable]
    st.caption(f"Keeps {', '.join(fixed[:-1])} and {fixed[-1]} fixed. The copper point is the chosen grade."
               + (" The vertical bars are the 95% prediction interval for a single stone." if has_interval
                  else " M1 has no prediction interval."))


def coefficient_tab(results):
    st.subheader("Coefficients and tests")
    model = st.selectbox("Model", list(MODELS), index=3, key="coef_model",
                         format_func=lambda key: f"{key} · {MODELS[key]}")
    result = results[model]
    fit = result["fit"]
    usd = model == "M1"
    r2, sigma, f_stat, df_resid = st.columns(4)
    r2.metric("R²", fmt_number(fit.get("r2", fit.get("r2_log")), 4))
    sigma.metric("Sigma" + (" (USD)" if usd else ""), fmt_number(fit.get("sigma", fit.get("sigma_log")), 2 if usd else 4))
    f_stat.metric("F", fmt_number(fit["F"]))
    df_resid.metric("Residual df", fmt_number(fit["df_resid"]))
    st.caption("M1 is fit on raw price, so sigma and the coefficients are in USD." if usd else
               f"{model} is fit on log price, so R², sigma and the coefficients are on the log price scale.")
    if any(term.startswith("spline_") for term in result["coefficients"]):
        st.caption("The table leaves out the spline terms. Each is only the weight of one basis function of log carat. "
                   "Only their sum, the price curve over carat, has a meaning, and the Predict tab draws it.")
    table = coefficient_table(result)
    four = lambda v: fmt_number(v, 4)
    formats = {"Coefficient": four, "Std. error": four, "t": lambda v: fmt_number(v, 2),
               "p": lambda v: "<0.0001" if v < 1e-4 else fmt_number(v, 4),
               "95% CI low": four, "95% CI high": four, "HC3 std. error": four}
    premium = PREMIUM
    shown = table.copy()
    if premium in shown:              # text, so terms without a premium show an empty cell, not "None"
        shown[premium] = shown[premium].map(lambda v: "" if np.isnan(v) else fmt_number(v, 2))
    st.dataframe(shown.style.format(formats), hide_index=True, width="stretch",
                 column_config={premium: st.column_config.TextColumn(alignment="right")})
    if premium in table:
        st.caption(f"{PREMIUM} = 100·(exp(coefficient) − 1), against the lowest level of each grade ({', '.join(f'{grade} {levels[0]}' for grade, levels in common.LEVELS.items())}) with the other inputs held fixed."
                   + (" For M5 the cut premium is taken at the geometric mean carat, because it changes with log carat."
                      if model == "M5" else ""))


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
    st.subheader("Observed prices in the training set")
    hist, trend = exploration_data()
    left, right = st.columns(2, gap="large")
    with left.container(border=True, key="distribution_panel"):
        st.markdown("**Price distribution**")
        chart = alt.Chart(hist).mark_bar(color=TEAL, opacity=0.85).encode(
            x=alt.X("low:Q", bin="binned", title="Price (USD)"), x2="high:Q",
            y=alt.Y("count:Q", title="Stones"),
            tooltip=[alt.Tooltip("low:Q", title="From USD", format=",.0f"),
                     alt.Tooltip("high:Q", title="To USD", format=",.0f"),
                     alt.Tooltip("count:Q", title="Stones")])
        show_chart(chart, 225)
    with right.container(border=True, key="weight_panel"):
        st.markdown("**Price by weight**")
        base = alt.Chart(trend).encode(x=alt.X("carat:Q", title="Weight (carat)"))
        band = base.mark_area(color=TEAL, opacity=0.17).encode(y=alt.Y("q25:Q", title="Price (USD)"), y2="q75:Q")
        line = base.mark_line(color=TEAL, point=True).encode(y="median:Q", tooltip=[
            alt.Tooltip("carat:Q", title="Carat", format=".2f"),
            alt.Tooltip("median:Q", title="Median (USD)", format=",.0f"),
            alt.Tooltip("count:Q", title="Stones")])
        show_chart(band + line, 225)
        st.caption(f"Each group is 0.1 carat wide, and only groups of at least {MIN_GROUP} stones are shown. "
                   "The line is the median, the shaded band holds the middle 50% of prices.")
    with st.container(border=True, key="grade_panel"):
        grade_chart(train)


def grade_chart(train):
    st.subheader("Median price by grade")
    grade = st.radio("Grade", list(GRADES), format_func=GRADES.get, horizontal=True)
    summary = train.groupby(grade).price.agg(median="median", count="size").reset_index()
    bars = alt.Chart(summary).mark_bar(color=COPPER, cornerRadiusEnd=3).encode(
        x=alt.X(f"{grade}:N", title=GRADES[grade], sort=common.LEVELS[grade]),
        y=alt.Y("median:Q", title="Median price (USD)"),
        tooltip=[alt.Tooltip(f"{grade}:N", title=GRADES[grade]),
                 alt.Tooltip("median:Q", title="Median (USD)", format=",.0f"),
                 alt.Tooltip("count:Q", title="Stones")])
    show_chart(bars, 205)
    st.caption("Stones in one bar can differ in weight and in the other two grades.")


def comparison_tab(results):
    st.subheader("Errors of the five models")
    split = st.radio("Source", ["Test set", "Cross-validation (5 folds)"], horizontal=True)
    test = split == "Test set"
    size = results["M1"]["n_test" if test else "n_train"]
    st.caption(f"{fmt_number(size)} stones · " + ("Test scores saved in the notebook of each model."
               if test else "Mean over 5 folds of the training set."))
    rows = []
    for name, description in MODELS.items():
        r = results[name]
        row = {"Model": name, "Specification": description}
        for key, label in METRICS.items():
            row[label] = r["test"][key] if test else r["cv"][key]["mean"]
        rows.append(row)
    formats = {label: st.column_config.NumberColumn(format="%.4f" if key == "R2" else "%.2f")
               for key, label in METRICS.items()}
    table = pd.DataFrame(rows)
    plot_panel, table_panel = st.columns([0.85, 1.65], gap="medium")
    with plot_panel.container(border=True, key="mae_panel"):
        st.markdown("**Mean absolute error**")
        bars = alt.Chart(table).mark_bar(color=TEAL, cornerRadiusEnd=3, size=18).encode(
            y=alt.Y("Model:N", title=None, sort=list(MODELS)),
            x=alt.X("MAE (USD):Q", title="MAE (USD)"),
            tooltip=["Model:N", alt.Tooltip("MAE (USD):Q", format=",.2f")])
        show_chart(bars, 180)
    with table_panel.container(border=True, key="score_panel"):
        st.markdown("**Scores**")
        st.dataframe(table, hide_index=True, column_config=formats, width="stretch")
    st.caption("MAE and RMSE measure the error in USD, MAPE in percent. Lower is better for all three. The closer R² is to 1, the more of the price variation the model explains.")


def about_tab(results):
    st.subheader("About this app")
    n_train, n_test = results["M1"]["n_train"], results["M1"]["n_test"]
    share = round(100 * n_train / (n_train + n_test))
    st.markdown(
        f"**Data.** The diamonds dataset: weight in carat, three grades (cut, color, clarity) and the price in USD. "
        f"After cleaning, {fmt_number(n_train + n_test)} stones remain. They are split {share}/{100 - share} with "
        f"the fixed seed {common.SPLIT_SEED}: {fmt_number(n_train)} stones to fit and validate the models, "
        f"{fmt_number(n_test)} for the test.")
    st.markdown("**Models.**\n\n" + "\n".join(f"- **{name}** · {description}" for name, description in MODELS.items()))
    st.markdown(
        "**Prediction interval.** For M2 to M5 the training stones are put in five bands of predicted price, "
        "and the 2.5% and 97.5% quantiles of the log residual in each band give the 95% interval for one stone "
        "of that band. M1 has none, because its raw-price prediction can be negative."
        + (" The measured coverage shown next to the interval, the share of test stones whose price lies inside "
           "their own interval, comes from `models/evaluation_extras.ipynb`." if interval_coverage() else ""))
    prices = load_train()["price"]
    narrow = narrow_interval_note(level_coverage())          # empty without models/results/extras.json
    st.markdown(
        "**Limits.**\n\n"
        "- A stone whose weight lies outside the observed carat range for its three grades is an extrapolation, "
        f"and so is a predicted price or interval outside the training prices ({fmt_number(prices.min())} to "
        f"{fmt_number(prices.max())} USD). The Predict tab warns in both cases.\n"
        "- M1 can give negative prices for small, low-grade stones.\n"
        + (f"- {narrow}\n" if narrow else "")
        + "- Prices are those of the dataset, not current market prices.\n"
        "- The test part was scored once, in the notebooks. This app never refits a model and never scores the test part.")
    st.markdown("**More.** The notebooks of each model are in `models/`, and the choice of the final model is "
                "explained in `eda/MODEL_DECISION.md`.")


def main():
    st.set_page_config(page_title="Diamond prices · Lab 01", layout="wide")
    st.html(ASSETS / "editorial.css")
    train = load_train()
    models = load_models()
    render_header(train, models[0])
    predict_tab, explore, compare, coefficients, about = st.tabs(
        ["Predict", "Explore", "Compare models", "Coefficients and tests", "About"])
    with predict_tab:
        prediction_tab(train, models)
    with explore:
        explore_tab(train)
    with compare:
        comparison_tab(models[0])
    with coefficients:
        coefficient_tab(models[0])
    with about:
        about_tab(models[0])


if __name__ == "__main__":
    main()
