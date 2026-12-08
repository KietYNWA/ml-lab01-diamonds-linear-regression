"""Checks on the prediction interval and the model formulas in app.py. Run from the repository root:

    python -m unittest discover tests -v
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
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
            at.selectbox[0].select(model).run()
            captions = " ".join(c.value for c in at.caption)
            self.assertEqual("Khoảng dự đoán 95%" in captions, expected, model)
            self.assertEqual("M1 không có khoảng dự đoán" in captions, not expected, model)


if __name__ == "__main__":
    unittest.main()
