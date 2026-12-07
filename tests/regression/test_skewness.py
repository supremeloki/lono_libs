import unittest

import numpy as np

from lono_libs.regression import Skewness


class TestSkewness(unittest.TestCase):
    def setUp(self):
        self.metric = Skewness()

    def test_symmetrical_residuals(self):
        y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        # Residuals are [0,0,0,0,0,0,0,0,0,0] -> skewness should be 0 (perfectly symmetrical)
        self.assertAlmostEqual(self.metric.calculate(y_true, y_pred), 0.0)

    def test_positive_residual_outlier(self):
        y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 5])  # Under-prediction
        # Residuals: [0,0,0,0,0,0,0,0,0,+5] (y_true - y_pred) -> right tail.
        calculated_skew = self.metric.calculate(y_true, y_pred)
        self.assertGreater(calculated_skew, 0.0)
        self.assertAlmostEqual(calculated_skew, 2.6667, places=4)

    def test_negative_residual_outlier(self):
        y_true = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_pred = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 15])  # Over-prediction
        # Residuals: [0,0,0,0,0,0,0,0,0,-5] -> left tail.
        calculated_skew = self.metric.calculate(y_true, y_pred)
        self.assertLess(calculated_skew, 0.0)
        self.assertAlmostEqual(calculated_skew, -2.6667, places=4)

    def test_small_inputs_nan(self):
        y_true = np.array([1])
        y_pred = np.array([1])
        # Skewness needs more than 1 sample to be meaningful, returns NaN for <2.
        self.assertTrue(np.isnan(self.metric.calculate(y_true, y_pred)))

    def test_empty_inputs(self):
        y_true = np.array([])
        y_pred = np.array([])
        self.assertTrue(np.isnan(self.metric.calculate(y_true, y_pred)))

    def test_calculate_from_proba_raises_error(self):
        with self.assertRaises(NotImplementedError):
            self.metric.calculate_from_proba(
                np.array([0.5, 1.5]), np.array([[0.1, 0.9], [0.8, 0.2]])
            )

    def test_matches_the_notebook_section_6_formula(self):
        """Cell 18 scores ``skew(y_true - y_pred)``; scipy is the reference."""
        from scipy.stats import skew

        rng = np.random.default_rng(7)
        y_true = rng.normal(size=500)
        y_pred = y_true + rng.normal(0.0, 0.4, 500)

        self.assertAlmostEqual(
            self.metric.calculate(y_true, y_pred), skew(y_true - y_pred), places=12
        )

    def test_is_the_exact_negative_of_the_section_17_formula(self):
        """Cell 40-46 scores ``skew(y_pred - y_true)``; the two must mirror."""
        from scipy.stats import skew

        from lono_libs.optimizer import MetricsOptimizer

        rng = np.random.default_rng(11)
        y_true = rng.normal(size=500)
        y_pred = y_true + rng.normal(0.0, 0.4, 500)
        section_17 = skew(y_pred - y_true)
        arena = MetricsOptimizer().calculate_metrics(y_true, y_pred)["Skewness"]

        self.assertAlmostEqual(self.metric.calculate(y_true, y_pred), -section_17, places=12)
        self.assertAlmostEqual(arena, section_17, places=12)
        # |score - 0| is what the notebook ranks on, so the winner is the same.
        self.assertAlmostEqual(
            abs(self.metric.calculate(y_true, y_pred)), abs(section_17), places=12
        )
