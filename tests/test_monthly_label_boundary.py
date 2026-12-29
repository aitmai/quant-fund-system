import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

from src.scoring.monthly_features import fetch_monthly_labels


class TestMonthlyLabelBoundary(unittest.TestCase):
    def _labels(self, returns_by_month):
        conn = MagicMock()
        cursor = conn.cursor.return_value.__enter__.return_value
        cursor.description = [("ticker",), ("month",), ("forward_return_pct",)]
        cursor.fetchall.return_value = [
            (f"T{i}", date(2025, month, 1), Decimal(value))
            for month, returns in returns_by_month.items()
            for i, value in enumerate(returns)
        ]
        return fetch_monthly_labels(conn, date(2025, 12, 31))

    def test_distinct_returns_exclude_exact_cutoff_within_each_month(self):
        labels = self._labels({1: range(10), 2: range(20), 3: range(100)})
        winners = labels[labels["outperform_label"] == 1]
        self.assertEqual(
            winners.groupby("month")["forward_return_pct"].min().to_dict(),
            {date(2025, 1, 1): 9, date(2025, 2, 1): 18, date(2025, 3, 1): 90},
        )
        self.assertEqual(len(winners), 13)

    def test_non_multiple_of_ten_keeps_two_highest_of_eleven(self):
        labels = self._labels({1: range(11)})
        self.assertEqual(labels["outperform_label"].tolist(), [0] * 9 + [1, 1])

    def test_tied_average_rank_at_cutoff_is_excluded_as_a_group(self):
        # Positions 17, 18 and 19 share rank 18/20. Only position 20 qualifies.
        labels = self._labels({1: [*range(16), 16, 16, 16, 17]})
        self.assertEqual(labels["outperform_label"].tolist(), [0] * 19 + [1])

    def test_equal_returns_above_cutoff_stay_together(self):
        labels = self._labels({1: [*range(8), 8, 8]})
        self.assertEqual(labels["outperform_label"].tolist(), [0] * 8 + [1, 1])
