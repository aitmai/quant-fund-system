import importlib.util
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "study_garch_horizon", "scripts/study_garch_horizon.py"
)
study_garch_horizon = importlib.util.module_from_spec(spec)
sys.modules["study_garch_horizon"] = study_garch_horizon
spec.loader.exec_module(study_garch_horizon)

TRAIN = study_garch_horizon.MIN_TRAINING_DAYS


def _returns(n):
    """Returns whose value IS their own position (1.0, 2.0, ...), so a
    test can tell exactly which rows a function was handed."""
    index = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(np.arange(1, n + 1, dtype=float), index=index)


class TestWalkForward(unittest.TestCase):
    """No network and no model fitting: both forecast functions are
    patched, so these tests are about which data each step sees."""

    def test_each_forecast_sees_only_returns_up_to_its_own_date(self):
        returns_pct = _returns(TRAIN + 30)
        seen_one_day, seen_horizon = [], []

        def fake_one_day(history, horizon=1):
            seen_one_day.append(history.copy())
            return 0.10

        def fake_horizon(history, horizon_days):
            seen_horizon.append((history.copy(), horizon_days))
            return 0.12

        with patch.object(study_garch_horizon, "garch_forecast_annualized", fake_one_day), \
             patch.object(study_garch_horizon, "garch_forecast_over_horizon_annualized", fake_horizon):
            results = study_garch_horizon.walk_forward(returns_pct, horizon_days=10, step_days=10)

        # Evaluation ends at positions TRAIN, TRAIN+10, TRAIN+20; a
        # fourth would leave no full 10-day forward window.
        self.assertEqual(len(results), 3)
        for i, history in enumerate(seen_one_day):
            end = TRAIN + 10 * i
            self.assertEqual(len(history), end)
            self.assertEqual(history.iloc[-1], float(end))  # last row seen is the evaluation date itself
            self.assertEqual(results["date"].iloc[i], returns_pct.index[end - 1])
        for history, horizon_days in seen_horizon:
            self.assertEqual(horizon_days, 10)
            self.assertLessEqual(history.iloc[-1], float(TRAIN + 20))

    def test_realized_target_is_the_following_window_only(self):
        returns_pct = _returns(TRAIN + 5)
        with patch.object(study_garch_horizon, "garch_forecast_annualized", return_value=0.10), \
             patch.object(study_garch_horizon, "garch_forecast_over_horizon_annualized", return_value=0.12):
            results = study_garch_horizon.walk_forward(returns_pct, horizon_days=5, step_days=5)

        self.assertEqual(len(results), 1)
        future = np.arange(TRAIN + 1, TRAIN + 6, dtype=float)  # the 5 rows AFTER the evaluation date
        expected = float(np.sqrt((future ** 2).mean()) / 100.0 * np.sqrt(252))
        self.assertAlmostEqual(results["realized_next"].iloc[0], expected, places=12)

    def test_dates_where_a_fit_fails_are_skipped_not_filled(self):
        returns_pct = _returns(TRAIN + 30)
        outcomes = iter([0.10, None, 0.10])
        with patch.object(study_garch_horizon, "garch_forecast_annualized", side_effect=lambda *a, **k: next(outcomes)), \
             patch.object(study_garch_horizon, "garch_forecast_over_horizon_annualized", return_value=0.12):
            results = study_garch_horizon.walk_forward(returns_pct, horizon_days=10, step_days=10)
        self.assertEqual(len(results), 2)

    def test_too_little_history_gives_an_empty_result(self):
        with patch.object(study_garch_horizon, "garch_forecast_annualized", return_value=0.10), \
             patch.object(study_garch_horizon, "garch_forecast_over_horizon_annualized", return_value=0.12):
            results = study_garch_horizon.walk_forward(_returns(TRAIN), horizon_days=10, step_days=5)
        self.assertTrue(results.empty)


class TestSummaries(unittest.TestCase):
    def _results(self):
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=4, freq="B"),
            "one_day": [0.10, 0.10, 0.30, 0.20],
            "over_horizon": [0.12, 0.12, 0.25, 0.20],
            "realized_next": [0.12, 0.14, 0.20, 0.20],
        })

    def test_summarize_reports_gap_error_and_bias(self):
        stats = study_garch_horizon.summarize(self._results())
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["mean_abs_gap"], (0.02 + 0.02 + 0.05 + 0.0) / 4)
        self.assertAlmostEqual(stats["max_abs_gap"], 0.05)
        self.assertAlmostEqual(stats["mean_gap"], (-0.02 - 0.02 + 0.05 + 0.0) / 4)
        self.assertAlmostEqual(stats["share_one_day_below"], 0.5)
        self.assertAlmostEqual(stats["bias_one_day"], (-0.02 - 0.04 + 0.10 + 0.0) / 4)
        self.assertAlmostEqual(stats["bias_over_horizon"], (0.0 - 0.02 + 0.05 + 0.0) / 4)
        self.assertAlmostEqual(stats["rmse_one_day"], np.sqrt((0.02**2 + 0.04**2 + 0.10**2) / 4))
        self.assertAlmostEqual(stats["rmse_over_horizon"], np.sqrt((0.02**2 + 0.05**2) / 4))
        # Closer on 3 of 4 dates; the tie on the last date does not count.
        self.assertAlmostEqual(stats["share_horizon_closer"], 0.75)

    def test_qlike_is_zero_for_a_perfect_forecast_and_positive_otherwise(self):
        realized = pd.Series([0.10, 0.20, 0.30])
        self.assertAlmostEqual(study_garch_horizon._qlike(realized, realized), 0.0)
        self.assertGreater(study_garch_horizon._qlike(realized * 1.5, realized), 0.0)
        self.assertGreater(study_garch_horizon._qlike(realized * 0.5, realized), 0.0)

    def test_dropping_the_most_influential_date_rescores_the_rest(self):
        results = self._results()
        trimmed = study_garch_horizon.without_most_influential_dates(results, top_n=1)
        # Date 3 (0.30 vs 0.25 against 0.20) has by far the largest
        # squared-error difference, so it is the one removed.
        self.assertEqual(trimmed["dropped_dates"], [results["date"].iloc[2]])
        self.assertEqual(trimmed["n"], 3)
        self.assertAlmostEqual(trimmed["rmse_one_day"], np.sqrt((0.02**2 + 0.04**2) / 3))
        self.assertAlmostEqual(trimmed["rmse_over_horizon"], np.sqrt((0.02**2) / 3))

    def test_paired_t_statistic_matches_the_textbook_formula(self):
        results = self._results()
        improvement = np.array([0.02**2, 0.04**2 - 0.02**2, 0.10**2 - 0.05**2, 0.0])
        expected = improvement.mean() / (improvement.std(ddof=1) / np.sqrt(4))
        self.assertAlmostEqual(study_garch_horizon.paired_t_statistic(results), expected)

    def test_paired_t_statistic_is_nan_when_it_cannot_be_computed(self):
        results = self._results().iloc[:1]
        self.assertTrue(np.isnan(study_garch_horizon.paired_t_statistic(results)))


if __name__ == "__main__":
    unittest.main()
