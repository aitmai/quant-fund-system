import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.scoring.monthly_features import join_features_to_next_month_labels
from src.scoring.validation import (
    format_validation,
    purged_walk_forward_splits,
    walk_forward_validate,
)


def _months(n, start=date(2024, 1, 1)):
    out, y, m = [], start.year, start.month
    for _ in range(n):
        out.append(date(y, m, 1))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _dataset(n_months=24, n_tickers=100, signal=True, seed=7):
    """Synthetic ticker-months. With signal=True the label is the top
    decile of a return driven by momentum_z; with signal=False the
    return is pure noise, so an honest validator must report ~no edge."""
    rng = np.random.default_rng(seed)
    rows = []
    for month in _months(n_months):
        momentum = rng.normal(size=n_tickers)
        noise = rng.normal(size=n_tickers)
        forward = (2.0 * momentum + noise) if signal else noise
        threshold = np.quantile(forward, 0.90)
        for i in range(n_tickers):
            rows.append({
                "ticker": f"T{i:03d}", "month": month,
                "momentum_z": momentum[i],
                "quality_z": rng.normal(), "value_z": rng.normal(),
                "lowvol_z": rng.normal(),
                "forward_return_pct": forward[i],
                "outperform_label": int(forward[i] >= threshold),
            })
    return pd.DataFrame(rows)


class TestPurgedSplits(unittest.TestCase):
    def test_embargo_month_is_never_in_training(self):
        months = _months(20)
        splits = list(purged_walk_forward_splits(months, min_train_months=12, embargo_months=1))
        self.assertTrue(splits)
        for train_months, test_month in splits:
            idx = months.index(test_month)
            # The month immediately before the test month is purged:
            # its label windows were not knowable at decision time.
            self.assertNotIn(months[idx - 1], train_months)
            self.assertEqual(max(train_months), months[idx - 2])
            self.assertGreaterEqual(len(train_months), 12)

    def test_no_split_without_enough_history(self):
        self.assertEqual(list(purged_walk_forward_splits(_months(10))), [])


class TestWalkForwardValidate(unittest.TestCase):
    def test_detects_real_signal_out_of_sample(self):
        result = walk_forward_validate(_dataset(signal=True))
        self.assertIsNotNone(result)
        self.assertGreater(result["roc_auc"], 0.75)
        self.assertGreater(result["lift_at_decile"], 2.0)
        self.assertGreater(result["information_coefficient"], 0.3)

    def test_reports_no_edge_on_noise(self):
        result = walk_forward_validate(_dataset(signal=False))
        self.assertIsNotNone(result)
        self.assertLess(result["roc_auc"], 0.60)
        self.assertLess(result["lift_at_decile"], 1.6)
        # The accuracy trap, made explicit: all-negative is ~90%.
        self.assertAlmostEqual(result["naive_accuracy"], 0.90, delta=0.02)

    def test_insufficient_history_returns_none_not_in_sample(self):
        self.assertIsNone(walk_forward_validate(_dataset(n_months=8)))
        self.assertIn("UNKNOWN", format_validation(None))


class TestNextMonthLabelJoin(unittest.TestCase):
    def test_feature_month_joins_next_month_label_only(self):
        features = pd.DataFrame({
            "ticker": ["AAA", "AAA"], "month": [date(2026, 1, 1), date(2026, 2, 1)],
            "momentum_z": [1.0, 2.0], "quality_z": [0.0, 0.0],
            "value_z": [0.0, 0.0], "lowvol_z": [0.0, 0.0],
        })
        labels = pd.DataFrame({
            "ticker": ["AAA", "AAA"], "month": [date(2026, 1, 1), date(2026, 2, 1)],
            "forward_return_pct": [99.0, 5.0], "outperform_label": [1, 0],
        })
        joined = join_features_to_next_month_labels(features, labels)
        # January features must carry February's label (5.0), never
        # January's own-month label (99.0 — the leaked one). February
        # features have no March label yet and are dropped.
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined.iloc[0]["month"], date(2026, 1, 1))
        self.assertEqual(joined.iloc[0]["label_month"], date(2026, 2, 1))
        self.assertEqual(joined.iloc[0]["forward_return_pct"], 5.0)

    def test_as_of_guard_drops_not_yet_knowable_labels(self):
        features = pd.DataFrame({
            "ticker": ["AAA"] * 3,
            "month": [date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1)],
            "momentum_z": [0.0] * 3, "quality_z": [0.0] * 3,
            "value_z": [0.0] * 3, "lowvol_z": [0.0] * 3,
        })
        labels = pd.DataFrame({
            "ticker": ["AAA"] * 3,
            "month": [date(2026, 2, 1), date(2026, 3, 1), date(2026, 4, 1)],
            "forward_return_pct": [1.0, 2.0, 3.0],
            "outperform_label": [0, 1, 1],
        })
        # As of mid-April, March/April labels' forward windows have not
        # concluded; only February's label (knowable during March) may
        # be trained on.
        joined = join_features_to_next_month_labels(
            features, labels, as_of_date=date(2026, 4, 15))
        self.assertEqual(list(joined["label_month"]), [date(2026, 2, 1)])


if __name__ == "__main__":
    unittest.main()
