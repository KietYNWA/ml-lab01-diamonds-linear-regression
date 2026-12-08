"""Checks on the shared data and helpers in common.py. Run from the repository root:

    python -m unittest discover tests -v
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = common.load_train(), common.load_test()

    def test_processed_files_match_a_fresh_build(self):
        common.check()

    def test_split_sizes(self):
        self.assertEqual((len(self.train), len(self.test)), (common.N_TRAIN, common.N_TEST))

    def test_no_row_is_in_both_parts(self):
        shared = self.train.merge(self.test, how="inner")
        self.assertEqual(len(shared), 0)

    def test_cleaning_rules_hold_in_both_parts(self):
        for part in (self.train, self.test):
            self.assertFalse(part.duplicated().any())
            self.assertTrue((part[["x", "y", "z"]] > 0).all().all())
            self.assertTrue(((part.y <= 20) & (part.z <= 20)).all())

    def test_grades_use_only_the_declared_levels(self):
        for part in (self.train, self.test):
            for grade, levels in common.LEVELS.items():
                self.assertTrue(part[grade].isin(levels).all(), grade)


class FoldTests(unittest.TestCase):
    def test_validation_folds_cover_each_training_row_exactly_once(self):
        folds = common.folds()
        self.assertEqual(len(folds), common.N_FOLDS)
        validation = np.concatenate([val for _, val in folds])
        self.assertEqual(sorted(validation), list(range(common.N_TRAIN)))

    def test_training_and_validation_indices_never_overlap(self):
        for fit, val in common.folds():
            self.assertEqual(len(np.intersect1d(fit, val)), 0)
            self.assertEqual(len(fit) + len(val), common.N_TRAIN)


class MetricTests(unittest.TestCase):
    def test_metrics_on_a_hand_computed_example(self):
        got = common.metrics([100, 200], [110, 180])
        self.assertAlmostEqual(got["MAE"], 15.0)
        self.assertAlmostEqual(got["RMSE"], np.sqrt(250))
        self.assertAlmostEqual(got["R2"], 0.9)
        self.assertAlmostEqual(got["MAPE"], 10.0)

    def test_smearing_factor_is_one_for_zero_residuals(self):
        self.assertEqual(common.smearing_factor(np.zeros(5)), 1.0)

    def test_smearing_factor_is_the_mean_of_exp_residuals(self):
        self.assertAlmostEqual(common.smearing_factor([np.log(2), -np.log(2)]), 1.25)


class InformationCriteriaTests(unittest.TestCase):
    def test_aic_bic_follow_the_notebook_convention(self):
        aic, bic = common.aic_bic(rss=100.0, k=3, n=50)
        self.assertAlmostEqual(aic, 50 * np.log(100) + 6)
        self.assertAlmostEqual(bic, 50 * np.log(100) + 3 * np.log(50))

    def test_log_price_models_are_shifted_by_twice_the_sum_of_log_prices(self):
        plain = common.aic_bic(100.0, 3, 50)
        shifted = common.aic_bic(100.0, 3, 50, log_price_sum=200.0)
        self.assertAlmostEqual(shifted[0] - plain[0], 400.0)
        self.assertAlmostEqual(shifted[1] - plain[1], 400.0)

    def test_table_reproduces_the_saved_log_scale_aic_of_m2(self):
        table = common.price_scale_criteria()
        saved = json.loads((common.ROOT / "models" / "results" / "m2.json").read_text(encoding="utf-8"))
        log_sum = np.log(common.load_train()["price"]).sum()
        self.assertAlmostEqual(table.loc["M2", "AIC"] - 2 * log_sum, saved["information_criteria"]["AIC"], places=3)

    def test_m1_keeps_its_saved_aic_because_it_already_models_price(self):
        table = common.price_scale_criteria()
        saved = json.loads((common.ROOT / "models" / "results" / "m1.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(table.loc["M1", "AIC"], saved["information_criteria"]["AIC"], places=3)
        self.assertAlmostEqual(table.loc["M1", "BIC"], saved["information_criteria"]["BIC"], places=3)

    def test_table_orders_the_models_and_has_five_rows(self):
        table = common.price_scale_criteria()
        self.assertEqual(list(table.index), ["M1", "M2", "M3", "M4", "M5"])
        self.assertEqual(table["dAIC"].idxmin(), "M5")
        self.assertTrue(table["AIC"].is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
