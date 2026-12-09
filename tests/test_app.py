"""Checks on the prediction interval, the model formulas and the page of app.py, including links,
the measured interval coverage (overall and by grade level) and the extrapolation warning. Run from the repository root:

    python -m unittest discover tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import app
import common


class AppIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = app.load_models()
        cls.test = common.load_test()
        cls.price = cls.test["price"].to_numpy(dtype=float)
        cls.frame = cls.test[common.FEATURES]

    def interval(self, model):
        price = app.predict(model, self.frame, self.models)
        return price, *app.predict_interval(price, app.interval_bands(model, self.models))

    def test_interval_picks_the_band_of_each_price_and_scales_it(self):
        edges = np.log([100.0, 200.0])
        quantiles = np.log([[0.5, 2.0], [0.8, 1.25], [0.9, 1.1]])      # one (low, high) factor pair per band
        low, high = app.predict_interval([50.0, 150.0, 250.0], (edges, quantiles))
        np.testing.assert_allclose(low, [25.0, 120.0, 225.0])
        np.testing.assert_allclose(high, [100.0, 187.5, 275.0])

    def test_m5_coverage_matches_the_saved_test_result(self):
        # The M5 notebook's own code gives 0.946908 (the value saved in m5.json) and the app's functions 0.946351.
        # The gap is 6 test stones priced 911 USD that lie exactly on the upper bound: the two orders of operations
        # put them on different sides (floating-point ties; models/evaluation_extras.ipynb, section 8.2).
        # So allow 0.2 percentage points (about 20 stones).
        _, low, high = self.interval("M5")
        coverage = ((self.price >= low) & (self.price <= high)).mean()
        saved = json.loads((ROOT / "models" / "results" / "m5.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(coverage, saved["test"]["interval95_coverage"], delta=0.002)

    def test_every_log_model_covers_about_95_percent_on_the_test_part(self):
        for model in ("M2", "M3", "M4", "M5"):
            _, low, high = self.interval(model)
            coverage = ((self.price >= low) & (self.price <= high)).mean()
            self.assertGreater(coverage, 0.94, model)       # observed 0.946 to 0.949 for M2 to M5 when this test was written
            self.assertLess(coverage, 0.955, model)

    def test_predictions_reproduce_the_saved_test_mae(self):
        for model in app.MODELS:
            price = app.predict(model, self.frame, self.models)
            saved = self.models[0][model]["test"]["MAE"]
            self.assertAlmostEqual(common.metrics(self.price, price)["MAE"], saved, places=3, msg=model)

    def test_m1_shows_no_interval_and_the_other_models_do(self):
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        for model, expected in (("M1", False), ("M2", True), ("M5", True)):
            at.selectbox(key="model").select(model).run()
            captions = " ".join(c.value for c in at.caption)
            self.assertEqual("95% prediction interval from" in captions, expected, model)
            self.assertEqual("M1 has no prediction interval" in captions, not expected, model)


STONE = {"carat": 1.0, "cut": "Very Good", "color": "G", "clarity": "VS2"}


class AppFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = common.load_train()
        cls.results = app.load_models()[0]

    def test_grade_sweep_runs_over_every_level_and_keeps_the_other_inputs(self):
        frame = app.sweep_frame("color", STONE, self.train)
        self.assertEqual(list(frame.columns), ["value", "carat", "cut", "color", "clarity"])
        self.assertEqual(list(frame["value"]), ["J", "I", "H", "G", "F", "E", "D"])
        self.assertEqual(list(frame["color"]), ["J", "I", "H", "G", "F", "E", "D"])
        self.assertEqual(set(frame["carat"]), {1.0})
        self.assertEqual(set(frame["cut"]), {"Very Good"})
        self.assertEqual(set(frame["clarity"]), {"VS2"})

    def test_carat_sweep_is_increasing_and_contains_the_chosen_carat_once(self):
        frame = app.sweep_frame("carat", {**STONE, "carat": 1.23}, self.train)
        self.assertEqual((frame["carat"] == 1.23).sum(), 1)
        self.assertTrue(frame["carat"].is_monotonic_increasing)
        self.assertEqual(list(frame["value"]), list(frame["carat"]))
        self.assertEqual(set(frame["clarity"]), {"VS2"})

    def test_coefficient_table_leaves_out_the_spline_rows(self):
        for model, rows in (("M3", 19), ("M4", 18), ("M5", 22)):
            table = app.coefficient_table(self.results[model])
            self.assertEqual(len(table), rows, model)
            self.assertFalse(table["Term"].str.startswith("spline_").any(), model)

    def test_premium_is_100_times_exp_minus_one_for_grade_dummies_only(self):
        table = app.coefficient_table(self.results["M3"]).set_index("Term")
        self.assertAlmostEqual(table.loc["cut_Ideal", app.PREMIUM], 17.2967, places=3)
        b = table.loc["clarity_IF", "Coefficient"]
        self.assertAlmostEqual(table.loc["clarity_IF", app.PREMIUM], 100 * (np.exp(b) - 1))
        self.assertTrue(np.isnan(table.loc["log_carat", app.PREMIUM]))
        m5 = app.coefficient_table(self.results["M5"]).set_index("Term")[app.PREMIUM]
        self.assertAlmostEqual(m5["cut[Ideal]"], 16.3427, places=3)
        self.assertTrue(np.isnan(m5["lc x cut[Ideal]"]))
        for model in ("M1", "M2"):
            self.assertNotIn(app.PREMIUM, app.coefficient_table(self.results[model]), model)

    def test_every_preset_is_a_common_stone_inside_its_observed_carat_range(self):
        self.assertEqual(len(app.PRESETS), 5)
        for label, stone in app.PRESETS.items():
            self.assertEqual(set(stone), set(common.FEATURES), label)
            for grade, levels in common.LEVELS.items():
                self.assertIn(stone[grade], levels, label)
            combo = self.train.loc[(self.train[list(common.LEVELS)] == pd.Series(
                {grade: stone[grade] for grade in common.LEVELS})).all(axis=1), "carat"]
            self.assertGreaterEqual(len(combo), app.MIN_GROUP, label)
            self.assertTrue(combo.min() <= stone["carat"] <= combo.max(), label)


class AppModelTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = app.load_models()
        cls.train = app.load_train()

    def price(self, model, stone):
        return app.predict(model, pd.DataFrame([stone])[common.FEATURES], self.models)[0]

    def test_all_models_frame_prices_one_stone_with_every_model_and_marks_the_chosen_one(self):
        table = app.all_models_frame(STONE, "M2", self.models)
        self.assertEqual(list(table["Model"]), ["M1", "M2", "M3", "M4", "M5"])
        self.assertEqual(list(table["Selected"]), ["", "●", "", "", ""])
        for model in app.MODELS:
            row = table.set_index("Model").loc[model]
            self.assertAlmostEqual(row["Predicted price (USD)"], self.price(model, STONE), places=6, msg=model)
            self.assertEqual(row["Test MAE (USD)"], self.models[0][model]["test"]["MAE"], model)
            if model == "M1":
                self.assertTrue(np.isnan(row["95% interval low"]) and np.isnan(row["95% interval high"]))
            else:
                low, high = app.predict_interval(np.array([self.price(model, STONE)]),
                                                 app.interval_bands(model, self.models))
                self.assertAlmostEqual(row["95% interval low"], low[0], places=6, msg=model)
                self.assertAlmostEqual(row["95% interval high"], high[0], places=6, msg=model)
                self.assertLess(row["95% interval low"], row["Predicted price (USD)"], model)
                self.assertLess(row["Predicted price (USD)"], row["95% interval high"], model)

    def test_effects_are_zero_at_the_reference_and_match_the_hand_difference(self):
        median = float(self.train["carat"].median())
        reference = {"carat": median, **{grade: levels[0] for grade, levels in common.LEVELS.items()}}
        negative = {"carat": 0.2, "cut": "Fair", "color": "J", "clarity": "I1"}      # M1 prices it at -4,447.52 USD
        cases = (("M1", negative, "carat"), ("M2", STONE, "color"), ("M3", STONE, "clarity"),
                 ("M4", STONE, "carat"), ("M5", STONE, "cut"))
        for model, stone, changed in cases:
            effects = app.effects_frame(model, stone, self.models, self.train).set_index("input")["change_usd"]
            self.assertEqual(list(effects.index), ["carat", "cut", "color", "clarity"], model)
            expected = self.price(model, stone) - self.price(model, {**stone, changed: reference[changed]})
            self.assertNotAlmostEqual(expected, 0.0, places=2, msg=model)
            self.assertAlmostEqual(effects[changed], expected, places=6, msg=model)
            at_reference = app.effects_frame(model, reference, self.models, self.train)["change_usd"]
            np.testing.assert_allclose(at_reference, 0.0, atol=1e-9, err_msg=model)
        m1 = app.effects_frame("M1", negative, self.models, self.train).set_index("input")["change_usd"]
        self.assertEqual(list(m1[["cut", "color", "clarity"]]), [0.0, 0.0, 0.0])     # the stone is at every grade reference


class AppPageTests(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertFalse(self.at.exception)

    def stone(self):
        return {"carat": self.at.number_input(key="carat").value,
                **{grade: self.at.selectbox(key=grade).value for grade in common.LEVELS}}

    def test_preset_sets_the_inputs_and_an_edit_returns_to_custom(self):
        self.assertEqual(self.stone(), STONE)
        self.assertEqual(self.at.selectbox(key="preset").value, app.CUSTOM)
        label = next(name for name, stone in app.PRESETS.items() if stone["carat"] == 2.01)
        self.at.selectbox(key="preset").select(label).run()
        self.assertEqual(self.stone(), {"carat": 2.01, "cut": "Premium", "color": "I", "clarity": "SI2"})
        self.assertEqual(self.at.selectbox(key="preset").value, label)
        self.assertFalse(self.at.warning)
        captions = " ".join(c.value for c in self.at.caption)
        self.assertIn("2.01 ct  ·  Premium  ·  I  ·  SI2", captions)
        self.assertNotIn("outside the observed range", captions)
        self.at.selectbox(key="preset").select(app.CUSTOM).run()      # "Custom" leaves the inputs alone
        self.assertEqual(self.stone()["carat"], 2.01)
        edits = (lambda: self.at.number_input(key="carat").set_value(2.1),      # each edit must undo the preset
                 lambda: self.at.selectbox(key="cut").select("Ideal"))
        for edit in edits:
            self.at.selectbox(key="preset").select(label).run()
            self.assertEqual(self.at.selectbox(key="preset").value, label)
            edit().run()
            self.assertEqual(self.at.selectbox(key="preset").value, app.CUSTOM)

    def test_compare_tab_switches_between_test_and_cross_validation_scores(self):
        source = next(r for r in self.at.radio if r.label == "Source")
        expected = {"Test set": (366.21, "10,755 stones"), "Cross-validation (5 folds)": (359.72, "43,017 stones")}
        for option, (mae, size) in expected.items():
            source.set_value(option).run()
            table = next(d.value for d in self.at.dataframe if "RMSE (USD)" in d.value.columns)
            self.assertAlmostEqual(float(table.loc[table["Model"] == "M4", "MAE (USD)"].iloc[0]), mae, places=2)
            self.assertTrue(any(c.value.startswith(size) for c in self.at.caption), option)

    def test_m1_warns_when_the_chosen_stone_itself_gets_a_negative_price(self):
        self.at.selectbox(key="model").select("M1")
        self.at.number_input(key="carat").set_value(0.2)
        for grade, level in (("cut", "Fair"), ("color", "J"), ("clarity", "I1")):
            self.at.selectbox(key=grade).select(level)
        self.at.run()
        self.assertEqual([w.value for w in self.at.warning], [app.NEGATIVE_STONE])

    def test_m1_grade_sweep_warns_when_another_level_goes_negative(self):
        self.at.selectbox(key="model").select("M1")
        self.at.number_input(key="carat").set_value(0.35)
        for grade, level in (("cut", "Ideal"), ("color", "E"), ("clarity", "VS2")):
            self.at.selectbox(key=grade).select(level)
        self.at.selectbox(key="sweep").select("clarity").run()          # M1 at this stone is 648 USD, at I1 it is -915
        self.assertEqual([w.value for w in self.at.warning], [app.NEGATIVE_SWEEP])     # one warning, not NEGATIVE_STONE

    def test_coefficient_tab_renders_for_every_model(self):
        for model in app.MODELS:
            self.at.selectbox(key="coef_model").select(model).run()
            self.assertFalse(self.at.exception, model)
        self.assertEqual(len(self.at.dataframe[-1].value), 22)          # M5 without its spline rows
        self.assertEqual(len([c for c in self.at.checkbox if c.key == "coef_spline"]), 0)      # the option is gone

    def test_grade_sweep_renders_for_every_variable_and_model(self):
        for variable in ["carat", *common.LEVELS]:
            self.at.selectbox(key="sweep").select(variable).run()
            for model in app.MODELS:
                self.at.selectbox(key="model").select(model).run()
                self.assertFalse(self.at.exception, (variable, model))
                title = "Price curve by carat" if variable == "carat" else f"Price by {app.GRADES[variable].lower()}"
                self.assertIn(title, [s.value for s in self.at.subheader], (variable, model))
                captions = " ".join(c.value for c in self.at.caption)
                self.assertEqual("M1 has no prediction interval" in captions, model == "M1", (variable, model))
                table = next(d.value for d in self.at.dataframe if "Selected" in d.value.columns)
                self.assertEqual(list(table.loc[table["Selected"] == "●", "Model"]), [model], (variable, model))
                effects = [c for c in self.at.get("vega_lite_chart") if "change_usd" in c.proto.spec]
                self.assertEqual(len(effects), 1, (variable, model))

    def test_every_tab_renders_the_new_sections(self):
        self.assertEqual([t.label for t in self.at.tabs],
                         ["Predict", "Explore", "Compare models", "Coefficients and tests", "About"])
        subheaders = [s.value for s in self.at.subheader]
        for title in ("All models for this stone", "What drives this price", "About this app"):
            self.assertIn(title, subheaders)
        about = " ".join(m.value for m in self.at.markdown)
        self.assertIn(f"seed {common.SPLIT_SEED}", about)
        self.assertIn("43,017 stones to fit", about)
        self.assertIn("eda/MODEL_DECISION.md", about)


def open_link(**query):
    """The app opened through a link with these query parameters, after its first run."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.query_params.update(query)
    return at.run()


def captions(at):
    return " ".join(c.value for c in at.caption)


class AppInputCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = app.load_models()

    def test_predict_refuses_a_grade_level_outside_common_levels_for_every_model(self):
        # Without the check, cut "Excellent" got grade code -1 in M1 and M2 and the Fair price in M4 and M5.
        wrong = (("cut", "Excellent"), ("cut", "ideal"), ("color", "K"), ("clarity", "SI3"), ("clarity", None))
        for model in app.MODELS:
            for grade, level in wrong:
                frame = pd.DataFrame([STONE, {**STONE, grade: level}])[common.FEATURES]     # one valid row, one not
                with self.assertRaisesRegex(ValueError, f"^{grade} must be one of", msg=(model, grade, level)):
                    app.predict(model, frame, self.models)

    def test_predict_accepts_every_declared_level(self):
        frame = pd.DataFrame([{**STONE, grade: level} for grade, levels in common.LEVELS.items()
                              for level in levels])[common.FEATURES]
        for model in app.MODELS:
            self.assertTrue(np.isfinite(app.predict(model, frame, self.models)).all(), model)


class AppLinkTests(unittest.TestCase):
    CARAT_RANGE = (0.2, 4.5)        # the carat range of the training part, the bounds of the carat input
    DEFAULT = {"model": "M4", **STONE, "sweep": "carat"}

    def test_start_inputs_are_the_defaults_without_a_query(self):
        self.assertEqual(app.start_inputs({}, self.CARAT_RANGE), self.DEFAULT)

    def test_start_inputs_take_every_valid_parameter(self):
        query = {"model": "M2", "carat": "1.234", "cut": "Very Good", "color": "E", "clarity": "VVS1", "sweep": "color"}
        self.assertEqual(app.start_inputs(query, self.CARAT_RANGE), {**query, "carat": 1.23})     # rounded to 0.01
        for carat in ("0.2", "4.5"):                                                     # the bounds are allowed
            self.assertEqual(app.start_inputs({"carat": carat}, self.CARAT_RANGE)["carat"], float(carat))

    def test_start_inputs_ignore_each_invalid_value(self):
        invalid = {"model": ["M6", "m2", ""], "carat": ["abc", "", "nan", "inf", "-1", "0.19", "4.51"],
                   "cut": ["Excellent", "ideal", "Very%20Good"], "color": ["K", "g"], "clarity": ["SI3", "vs2"],
                   "sweep": ["price", "Weight (carat)"]}
        for key, values in invalid.items():
            for value in values:
                self.assertEqual(app.start_inputs({key: value}, self.CARAT_RANGE), self.DEFAULT, (key, value))

    def test_a_link_opens_the_page_on_its_stone_once_and_never_writes_to_the_address(self):
        query = {"model": "M2", "carat": "1.5", "cut": "Ideal", "color": "E", "clarity": "VS1", "sweep": "color"}
        at = open_link(**query)
        self.assertFalse(at.exception)
        self.assertEqual({key: at.selectbox(key=key).value for key in ("model", "cut", "color", "clarity", "sweep")},
                         {key: query[key] for key in ("model", "cut", "color", "clarity", "sweep")})
        self.assertEqual(at.number_input(key="carat").value, 1.5)
        self.assertEqual(at.selectbox(key="preset").value, app.CUSTOM)
        self.assertIn("Predicted price · M2", [m.label for m in at.metric])
        self.assertIn("1.50 ct  ·  Ideal  ·  E  ·  VS1", captions(at))
        self.assertIn("Price by color", [s.value for s in at.subheader])
        at.selectbox(key="model").select("M3").run()          # later runs keep the user's choice, not the link's
        at.number_input(key="carat").set_value(0.9).run()
        self.assertEqual((at.selectbox(key="model").value, at.number_input(key="carat").value), ("M3", 0.9))
        self.assertEqual(at.selectbox(key="cut").value, "Ideal")
        self.assertEqual(at.query_params, query)

    def test_invalid_link_values_are_ignored_without_a_message(self):
        at = open_link(model="M9", carat="9", cut="Excellent", color="K", clarity="", sweep="depth")
        self.assertFalse(at.exception)
        self.assertEqual({"model": at.selectbox(key="model").value, "carat": at.number_input(key="carat").value,
                          **{key: at.selectbox(key=key).value for key in ("cut", "color", "clarity", "sweep")}},
                         self.DEFAULT)
        self.assertFalse(at.warning)
        self.assertFalse(at.error)


SCRIPT = "import app\n\napp.main()\n"       # runs the module imported above, so a patch on it reaches the page


class AppCoverageTests(unittest.TestCase):
    SHARES = {"M2": 0.9492, "M3": 0.9464, "M4": 0.9494, "M5": 0.9464}
    # Rows of interval_test_part.by_group as models/evaluation_extras.ipynb writes them (coverage in percent),
    # with the values of the saved file rounded to 0.001
    GROUPS = [{"group": "all", "level": "all stones", "n": 10755, "M2": 94.923, "M3": 94.644, "M4": 94.942, "M5": 94.635},
              {"group": "cut", "level": "Fair", "n": 292, "M2": 87.671, "M3": 91.781, "M4": 87.329, "M5": 88.014},
              {"group": "cut", "level": "Very Good", "n": 2376, "M2": 95.581, "M3": 95.539, "M4": 95.918, "M5": 95.875},
              {"group": "cut", "level": "Ideal", "n": 4266, "M2": 94.655, "M3": 94.233, "M4": 94.726, "M5": 94.609},
              {"group": "color", "level": "J", "n": 559, "M2": 92.308, "M3": 89.982, "M4": 90.519, "M5": 90.340},
              {"group": "color", "level": "G", "n": 2216, "M2": 95.803, "M3": 95.939, "M4": 96.480, "M5": 96.435},
              {"group": "clarity", "level": "I1", "n": 148, "M2": 55.405, "M3": 73.649, "M4": 75.676, "M5": 76.351},
              {"group": "clarity", "level": "VS2", "n": 2494, "M2": 95.589, "M3": 96.111, "M4": 96.792, "M5": 96.311},
              {"group": "carat", "level": "2.0 and above", "n": 467, "M2": 93.362, "M3": 93.362, "M4": 94.004, "M5": 91.006},
              {"group": "app band", "level": "band 1", "n": 2133, "M2": 95.397, "M3": 94.112, "M4": 95.715, "M5": 94.747}]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "extras.json"         # a temporary file, never models/results/extras.json

    def write(self, content):
        self.path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")

    def page(self, **query):
        """The app with its extras file replaced by self.path, opened through a link with these query parameters."""
        patch = mock.patch.object(app, "EXTRAS", self.path)
        patch.start()
        self.addCleanup(patch.stop)
        at = AppTest.from_string(SCRIPT, default_timeout=120)
        at.query_params.update(query)
        return at.run()

    def test_coverage_is_read_for_m2_to_m5_from_the_extras_file(self):
        self.write({"interval_coverage_test": {**self.SHARES, "M1": 0.5}, "another_key": 1})
        self.assertEqual(app.interval_coverage(self.path), self.SHARES)     # M1 has no interval

    def test_a_missing_or_unusable_extras_file_gives_no_coverage(self):
        self.assertEqual(app.interval_coverage(self.path), {})               # the file does not exist
        for content in ("{not json", [0.95], {"another_key": 1}, {"interval_coverage_test": [0.95]},
                        {"interval_coverage_test": {"M2": "94.9%", "M3": 94.6, "M4": None, "M5": True}}):
            self.write(content)
            self.assertEqual(app.interval_coverage(self.path), {}, content)

    def test_the_interval_caption_gives_the_measured_coverage_of_the_chosen_model(self):
        self.write({"interval_coverage_test": self.SHARES})
        at = self.page()
        self.assertFalse(at.exception)
        for model, shown in (("M4", "94.9%"), ("M3", "94.6%"), ("M1", None)):
            at.selectbox(key="model").select(model).run()
            if shown:
                self.assertIn(f" USD · measured coverage over all test stones: {shown}", captions(at), model)
            else:
                self.assertNotIn("measured coverage", captions(at), model)
        self.assertIn("comes from `models/evaluation_extras.ipynb`", " ".join(m.value for m in at.markdown))

    def test_without_the_extras_file_the_page_shows_no_coverage_and_no_error(self):
        at = self.page()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertFalse(at.warning)
        self.assertIn("95% prediction interval from", captions(at))
        self.assertNotIn("measured coverage", captions(at))
        self.assertNotIn("evaluation_extras", " ".join(m.value for m in at.markdown))
        self.assertNotIn("too narrow", " ".join(m.value for m in at.markdown))

    def test_level_coverage_is_read_for_the_grade_levels_of_the_extras_file(self):
        self.write({"interval_coverage_test": self.SHARES, "interval_test_part": {"by_group": self.GROUPS}})
        coverage = app.level_coverage(self.path)
        self.assertEqual(set(coverage), {("cut", "Fair"), ("cut", "Very Good"), ("cut", "Ideal"), ("color", "J"),
                                         ("color", "G"), ("clarity", "I1"), ("clarity", "VS2")})   # not all, carat, band
        n, shares = coverage[("clarity", "I1")]
        self.assertEqual((n, list(shares)), (148, ["M2", "M3", "M4", "M5"]))
        self.assertAlmostEqual(shares["M2"], 0.55405)                          # percent in the file, a share here
        self.assertEqual(app.level_coverage(self.path.with_name("missing.json")), {})
        bad_rows = [{"group": "clarity", "level": "I2", "n": 148, "M2": 55.4},          # not a level of common.LEVELS
                    {"group": "clarity", "level": "I1", "n": 0, "M2": 55.4},
                    {"group": "clarity", "level": "I1", "n": "148", "M2": 55.4},
                    {"group": "clarity", "level": "I1", "n": 148, "M2": "55.4%", "M3": 155, "M4": None, "M5": True},
                    {"group": ["clarity"], "level": "I1", "n": 148, "M2": 55.4}, ["clarity", "I1", 148, 55.4]]
        for content in ("{not json", {"interval_test_part": {}}, {"interval_test_part": {"by_group": 3}},
                        {"interval_test_part": {"by_group": bad_rows}}):
            self.write(content)
            self.assertEqual(app.level_coverage(self.path), {}, content)

    def test_a_level_is_under_covered_more_than_two_binomial_standard_errors_below_95_percent(self):
        # With 475 stones one binomial standard error, √(0.95·0.05/475), is 1 percentage point: the limit is 93%.
        self.assertTrue(app.under_covered(0.929, 475))
        self.assertFalse(app.under_covered(0.931, 475))
        self.assertTrue(app.under_covered(0.931, 4750))                  # more stones, a closer limit (94.4%)
        self.assertFalse(app.under_covered(0.99, 475))                   # above 95%
        self.write({"interval_test_part": {"by_group": self.GROUPS}})
        coverage = app.level_coverage(self.path)
        poor = {"carat": 1.0, "cut": "Fair", "color": "J", "clarity": "I1"}
        levels = lambda model, stone: [(grade, level, round(100 * share, 3))
                                       for share, grade, level in app.under_covered_levels(model, stone, coverage)]
        self.assertEqual(levels("M5", poor), [("clarity", "I1", 76.351), ("cut", "Fair", 88.014), ("color", "J", 90.34)])
        self.assertEqual(levels("M3", poor), [("clarity", "I1", 73.649), ("color", "J", 89.982), ("cut", "Fair", 91.781)])
        self.assertEqual(levels("M1", poor), [])                                         # no interval
        self.assertEqual(levels("M3", {**STONE, "cut": "Ideal"}), [("cut", "Ideal", 94.233)])   # 2.3 errors below
        self.assertEqual(levels("M2", {**STONE, "cut": "Ideal"}), [])                    # 1.0 error below
        for model in app.MODELS:
            self.assertEqual(levels(model, STONE), [], model)                            # all above 95%

    def test_a_link_to_an_under_covered_level_shows_the_coverage_of_that_level(self):
        self.write({"interval_coverage_test": self.SHARES, "interval_test_part": {"by_group": self.GROUPS}})
        at = self.page(model="M2", clarity="I1")
        self.assertFalse(at.exception)
        self.assertIn(" USD · measured coverage over all test stones: 94.9% · clarity I1 test stones: 55.4%", captions(at))
        self.assertEqual(captions(at).count("test stones"), 2)          # all stones and I1; cut Very Good, color G: not
        at = self.page(model="M5", cut="Fair", color="J", clarity="I1")                   # lowest share first
        self.assertIn(" · measured coverage over all test stones: 94.6% · clarity I1 test stones: 76.4% · cut Fair test "
                      "stones: 88.0% · color J test stones: 90.3%", captions(at))
        at.selectbox(key="model").select("M1").run()
        self.assertNotIn("test stones", captions(at))

    def test_an_ordinary_stone_shows_only_the_overall_coverage_and_about_names_the_narrow_levels(self):
        self.write({"interval_coverage_test": self.SHARES, "interval_test_part": {"by_group": self.GROUPS}})
        at = self.page()                                                    # 1.00 ct, Very Good, G, VS2
        for model in ("M2", "M3", "M4", "M5"):
            at.selectbox(key="model").select(model).run()
            self.assertEqual(captions(at).count("test stones"), 1, model)   # "measured coverage over all test stones"
        about = " ".join(m.value for m in at.markdown)
        self.assertIn("- The 95% interval is too narrow for some grade levels: ", about)
        self.assertIn("below 95% with every model M2 to M5 for clarity I1 (55.4% to 76.4%, depending on the model), "
                      "cut Fair (87.3% to 91.8%) and color J (90.0% to 92.3%), and with some models for cut Ideal (M3).",
                      about)

    def test_a_saved_extras_file_matches_the_coverage_of_the_app_interval(self):
        if not app.EXTRAS.exists():
            self.skipTest("models/results/extras.json is written by models/evaluation_extras.ipynb")
        coverage, by_level = app.interval_coverage(), app.level_coverage()
        self.assertEqual(set(coverage), {"M2", "M3", "M4", "M5"}, "each share must be a number between 0 and 1")
        self.assertEqual(set(by_level), {(grade, level) for grade, levels in common.LEVELS.items() for level in levels})
        models, test = app.load_models(), common.load_test()
        price = test["price"].to_numpy(dtype=float)
        for model, share in coverage.items():
            low, high = app.predict_interval(app.predict(model, test[common.FEATURES], models),
                                             app.interval_bands(model, models))
            inside = (price >= low) & (price <= high)
            # 0.2 percentage points, as for the saved M5 coverage above (test stones lying on a bound).
            self.assertAlmostEqual(share, inside.mean(), delta=0.002, msg=model)
            for (grade, level), (n, shares) in by_level.items():
                stones = (test[grade] == level).to_numpy()
                self.assertEqual(n, stones.sum(), (grade, level))
                # Up to the test stones lying on a bound: at most 10 for any model (evaluation_extras, section 8.2).
                self.assertLessEqual(abs(shares[model] * n - inside[stones].sum()), 10, (model, grade, level))


class AppExtrapolationTests(unittest.TestCase):
    PRICES = "the range of training prices (326 to 18,823 USD)"

    @classmethod
    def setUpClass(cls):
        cls.train = app.load_train()

    def notes(self, stone, price, interval=None):
        return app.extrapolation_notes(stone, price, interval, self.train)

    def test_there_are_no_notes_inside_the_training_data(self):
        self.assertEqual(self.notes(STONE, 5576.75, (4294.22, 6629.32)), [])          # M4 for the default stone
        self.assertEqual(self.notes(STONE, 5407.0), [])                               # M1: no interval to check
        self.assertEqual(self.notes(STONE, 326.0, (326.0, 18823.0)), [])              # the bounds are inside

    def test_a_note_gives_the_carat_range_of_the_three_grades(self):
        outside = {"carat": 4.5, "cut": "Ideal", "color": "D", "clarity": "IF"}       # observed 0.31 to 1.07 ct
        self.assertEqual(self.notes(outside, 5000.0, (4000.0, 6000.0)), [
            "The chosen weight lies outside the observed range for this combination of three grades "
            "(0.31 to 1.07 ct)."])
        absent = {"carat": 1.0, "cut": "Fair", "color": "J", "clarity": "IF"}         # no training stone
        self.assertEqual(self.notes(absent, 5000.0, (4000.0, 6000.0)),
                         ["This combination of three grades does not occur in the training set."])

    def test_a_note_compares_the_price_or_else_the_interval_with_the_training_prices(self):
        cases = (((20000.0, None), "The predicted price lies above"),
                 ((300.0, None), "The predicted price lies below"),
                 ((20000.0, (15000.0, 25000.0)), "The predicted price lies above"),    # one note, not two
                 ((16971.0, (12650.0, 21180.0)), "The upper end of the 95% prediction interval lies above"),
                 ((335.0, (269.0, 425.0)), "The lower end of the 95% prediction interval lies below"))
        for (price, interval), start in cases:
            self.assertEqual(self.notes(STONE, price, interval), [f"{start} {self.PRICES}."], (price, interval))

    def test_the_last_sentence_of_the_warning_depends_on_the_reason(self):
        outside = {"carat": 4.5, "cut": "Ideal", "color": "D", "clarity": "IF"}       # observed 0.31 to 1.07 ct
        absent = {"carat": 1.0, "cut": "Fair", "color": "J", "clarity": "IF"}         # no training stone
        cases = (((outside, 5000.0, (4000.0, 6000.0)), "stones"),
                 ((absent, 5000.0, (4000.0, 6000.0)), "stones"),
                 ((outside, 20000.0, (15000.0, 25000.0)), "stones"),     # carat and price: no stones at all wins
                 ((STONE, 20000.0, None), "price"),
                 ((STONE, 300.0, (250.0, 400.0)), "price"),
                 ((STONE, 16971.0, (12650.0, 21180.0)), "interval"),
                 ((STONE, 335.0, (269.0, 425.0)), "interval"))
        for (stone, price, interval), kind in cases:
            reasons = app.extrapolation_reasons(stone, price, interval, self.train)
            warning = app.extrapolation_warning(reasons)
            self.assertEqual(warning, "**Extrapolation.** " + " ".join(self.notes(stone, price, interval)) + " "
                             + app.MEANING[kind], (stone, price, interval))
        self.assertEqual(app.MEANING["stones"],
                         "The training part has no stones there, so these numbers rest only on the form of the model.")
        self.assertEqual(app.MEANING["interval"], "No training stone has a price there, so this end of the interval "
                                                  "rests only on the form of the model.")

    def test_a_stone_far_outside_the_data_gets_one_warning_with_both_reasons(self):
        at = open_link(model="M4", carat="4.5", cut="Ideal", color="D", clarity="IF")    # M4: 108,386 USD
        self.assertEqual(len(at.warning), 1)
        warning = at.warning[0].value
        self.assertTrue(warning.startswith("**Extrapolation.** The chosen weight lies outside"), warning)
        self.assertIn("(0.31 to 1.07 ct). The predicted price lies above " + self.PRICES, warning)
        self.assertTrue(warning.endswith(app.MEANING["stones"]), warning)
        self.assertNotIn("outside the observed range", captions(at))                     # said once, in the warning

    def test_an_interval_end_beyond_the_training_prices_gets_a_warning(self):
        at = open_link(model="M4", carat="1.76", cut="Ideal", color="G", clarity="VS1")  # 16,971, up to 21,180 USD
        self.assertEqual(len(at.warning), 1)
        self.assertIn("The upper end of the 95% prediction interval lies above", at.warning[0].value)
        self.assertTrue(at.warning[0].value.endswith(app.MEANING["interval"]), at.warning[0].value)
        at = open_link(model="M4", carat="0.2", cut="Ideal", color="E", clarity="VS2")   # 335, down to 269 USD
        self.assertEqual(len(at.warning), 1)
        self.assertIn("The lower end of the 95% prediction interval lies below", at.warning[0].value)
        self.assertTrue(at.warning[0].value.endswith(app.MEANING["interval"]), at.warning[0].value)

    def test_m1_below_the_lowest_training_price_gets_a_warning_before_the_chart_warning(self):
        at = open_link(model="M1", carat="0.3", cut="Ideal", color="E", clarity="VS2")   # M1: 208.81 USD
        warnings = [w.value for w in at.warning]
        self.assertEqual(len(warnings), 2, warnings)            # the chart reaches -54.62 USD at the smallest carat
        self.assertIn("The predicted price lies below " + self.PRICES, warnings[0])
        self.assertTrue(warnings[0].endswith(app.MEANING["price"]), warnings[0])
        self.assertEqual(warnings[1], app.NEGATIVE_SWEEP)

    def test_a_negative_m1_price_keeps_its_own_warning_and_the_reasons_become_a_note(self):
        at = open_link(model="M1", carat="0.2", cut="Fair", color="J", clarity="I1")     # M1: -4,447.52 USD
        self.assertEqual([w.value for w in at.warning], [app.NEGATIVE_STONE])
        self.assertIn("for this combination of three grades (0.70 to 4.50 ct). The predicted price lies below "
                      + self.PRICES, captions(at))

    def test_the_about_tab_names_both_kinds_of_extrapolation(self):
        about = " ".join(m.value for m in open_link().markdown)
        self.assertIn("outside the training prices (326 to 18,823 USD). The Predict tab warns in both cases.", about)


if __name__ == "__main__":
    unittest.main()
