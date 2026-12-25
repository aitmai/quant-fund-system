import unittest
from datetime import date

import pandas as pd

from src.scoring.evaluation import _precision_at_top, walk_forward_evaluate

FEATURES = ["momentum_z", "quality_z", "value_z", "lowvol_z"]


def _dataset(months=8, tickers=20, signal=True):
    """Monthly rows where the top 2 of 20 tickers outperform, matching
    the top-decile label. With signal=True momentum_z separates them
    cleanly. With signal=False momentum_z is fixed by ticker index and
    the outperformers rotate every month, so last month's winners say
    nothing about this month's."""
    rows = []
    for month_index in range(months):
        month = date(2025 + month_index // 12, month_index % 12 + 1, 1)
        winners = {0, 1} if signal else {(month_index * 2) % tickers,
                                         (month_index * 2 + 1) % tickers}
        for ticker_index in range(tickers):
            label = 1 if ticker_index in winners else 0
            if signal:
                momentum = 2.0 if label else -0.2 + ticker_index * 0.01
            else:
                momentum = float(ticker_index)
            rows.append({
                "ticker": f"T{ticker_index:02d}",
                "month": month,
                "momentum_z": momentum,
                "quality_z": 0.0,
                "value_z": None if ticker_index % 5 == 0 else 0.1,
                "lowvol_z": 0.0,
                "outperform_label": label,
            })
    return pd.DataFrame(rows)


class TestWalkForwardEvaluate(unittest.TestCase):
    def test_embargo_month_is_never_trained_on(self):
        # 8 months of data, minimum 3 training months, 1 embargo month.
        # The first test month must be month 5: train on months 1-3,
        # month 4 is the embargo, month 5 is tested. If the embargo
        # were missing, month 4 would be tested with months 1-3 as
        # training and its labels would overlap the training window.
        result = walk_forward_evaluate(
            _dataset(months=8), FEATURES, min_train_months=3, embargo_months=1
        )
        self.assertEqual(result.folds[0].test_month, date(2025, 5, 1))
        self.assertEqual(result.folds[0].train_months, 3)
        # Expanding window: each later fold trains on one more month.
        self.assertEqual([f.train_months for f in result.folds], [3, 4, 5, 6])
        self.assertEqual(
            [f.test_month for f in result.folds],
            [date(2025, 5, 1), date(2025, 6, 1), date(2025, 7, 1), date(2025, 8, 1)],
        )

    def test_strong_signal_scores_well_out_of_sample(self):
        result = walk_forward_evaluate(
            _dataset(months=8), FEATURES, min_train_months=3, embargo_months=1
        )
        summary = result.summary()
        self.assertEqual(summary["folds"], 4)
        self.assertEqual(summary["oos_rows"], 80)
        self.assertEqual(len(result.predictions), result.oos_rows)
        self.assertEqual(result.predictions[0].month, date(2025, 5, 1))
        self.assertEqual(result.predictions[0].ticker, "T00")
        self.assertGreater(result.predictions[0].score, result.predictions[2].score)
        self.assertGreater(summary["mean_roc_auc"], 0.9)
        self.assertGreater(summary["pooled_roc_auc"], 0.9)
        # Base rate is 2/20 by construction. A working ranking should
        # put far more than 10% winners in its predicted top decile.
        self.assertAlmostEqual(summary["mean_base_rate"], 0.10)
        self.assertGreater(summary["mean_precision_at_top"], 0.5)
        self.assertGreater(summary["mean_lift"], 5.0)

    def test_no_signal_does_not_look_like_a_working_model(self):
        # The honest-negative case: when the feature carries no
        # information about next month's winners, the evaluation should
        # say so instead of dressing it up.
        result = walk_forward_evaluate(
            _dataset(months=12, signal=False), FEATURES,
            min_train_months=3, embargo_months=1,
        )
        self.assertLess(result.summary()["mean_roc_auc"], 0.75)

    def test_single_class_test_month_is_skipped_and_reported(self):
        dataset = _dataset(months=8)
        last_month = dataset["month"].max()
        dataset.loc[dataset["month"] == last_month, "outperform_label"] = 0
        result = walk_forward_evaluate(
            dataset, FEATURES, min_train_months=3, embargo_months=1
        )
        self.assertEqual(len(result.skipped_folds), 1)
        self.assertEqual(result.skipped_folds[0].test_month, last_month)
        self.assertIn("one label class", result.skipped_folds[0].reason)
        self.assertEqual(len(result.folds), 3)
        self.assertEqual(len(result.predictions), 80)

    def test_not_enough_history_returns_no_folds_not_a_fake_zero(self):
        result = walk_forward_evaluate(
            _dataset(months=6), FEATURES, min_train_months=12, embargo_months=1
        )
        summary = result.summary()
        self.assertEqual(summary["folds"], 0)
        self.assertIsNone(summary["mean_roc_auc"])
        self.assertIsNone(summary["mean_precision_at_top"])

    def test_empty_dataset_returns_no_folds(self):
        dataset = _dataset(months=1).iloc[0:0]
        result = walk_forward_evaluate(dataset, FEATURES)
        self.assertEqual(result.summary()["folds"], 0)

    def test_invalid_inputs_raise(self):
        dataset = _dataset(months=8)
        with self.assertRaises(ValueError):
            walk_forward_evaluate(dataset, FEATURES, top_fraction=0)
        with self.assertRaises(ValueError):
            walk_forward_evaluate(dataset, FEATURES, embargo_months=-1)
        with self.assertRaises(ValueError):
            walk_forward_evaluate(dataset, ["missing_feature"])
        bad_labels = dataset.copy()
        bad_labels.loc[0, "outperform_label"] = 2
        with self.assertRaises(ValueError):
            walk_forward_evaluate(bad_labels, FEATURES)
        duplicated = pd.concat([dataset, dataset.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            walk_forward_evaluate(duplicated, FEATURES)


class TestPrecisionAtTop(unittest.TestCase):
    def test_top_decile_precision(self):
        labels = [1, 1] + [0] * 18
        scores = [0.9, 0.8] + [0.1] * 18
        self.assertEqual(_precision_at_top(labels, scores, 0.10), 1.0)

    def test_ties_break_by_ticker_not_row_order(self):
        # All scores equal, so the top slice is decided by ticker name.
        # Reversing the input order must not change the answer.
        labels = [1, 0, 0, 0]
        scores = [0.5, 0.5, 0.5, 0.5]
        tickers = ["AAA", "BBB", "CCC", "DDD"]
        forward = _precision_at_top(labels, scores, 0.25, tickers)
        backward = _precision_at_top(labels[::-1], scores, 0.25, tickers[::-1])
        self.assertEqual(forward, 1.0)
        self.assertEqual(backward, forward)


if __name__ == "__main__":
    unittest.main()
