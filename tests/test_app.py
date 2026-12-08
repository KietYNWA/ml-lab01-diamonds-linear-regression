"""Checks on the prediction interval and the model formulas in app.py. Run from the repository root:

    python -m unittest discover tests -v
"""
import json
import sys
import unittest
from pathlib import Path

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
        # The M5 notebook rerun in the pinned environment also gives 0.9464 where the saved file says 0.9469
        # (6 of 10,755 stones, cause not found), so allow 0.2 percentage points (about 20 stones).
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

    def test_coefficient_table_hides_spline_rows_unless_asked(self):
        for model, hidden, shown in (("M4", 18, 49), ("M5", 22, 53), ("M3", 19, 19)):
            self.assertEqual(len(app.coefficient_table(self.results[model], False)), hidden, model)
            self.assertEqual(len(app.coefficient_table(self.results[model], True)), shown, model)

    def test_premium_is_100_times_exp_minus_one_for_grade_dummies_only(self):
        table = app.coefficient_table(self.results["M3"], False).set_index("Term")
        self.assertAlmostEqual(table.loc["cut_Ideal", app.PREMIUM], 17.2967, places=3)
        b = table.loc["clarity_IF", "Coefficient"]
        self.assertAlmostEqual(table.loc["clarity_IF", app.PREMIUM], 100 * (np.exp(b) - 1))
        self.assertTrue(np.isnan(table.loc["log_carat", app.PREMIUM]))
        m5 = app.coefficient_table(self.results["M5"], False).set_index("Term")[app.PREMIUM]
        self.assertAlmostEqual(m5["cut[Ideal]"], 16.3427, places=3)
        self.assertTrue(np.isnan(m5["lc x cut[Ideal]"]))
        for model in ("M1", "M2"):
            self.assertNotIn(app.PREMIUM, app.coefficient_table(self.results[model], False), model)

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
            table = next(d.value for d in self.at.dataframe if "Model" in d.value.columns)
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
        self.at.checkbox(key="coef_spline").check().run()
        self.assertEqual(len(self.at.dataframe[-1].value), 53)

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


if __name__ == "__main__":
    unittest.main()
