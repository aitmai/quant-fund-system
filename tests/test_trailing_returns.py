import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

from src.gui.queries import get_trailing_returns

LATEST = date(2026, 12, 23)


def _returns(cumulative_by_days_ago):
    rows = [
        {"snapshot_date": LATEST - timedelta(days=d), "cumulative_return_pct": None if pct is None else Decimal(pct)}
        for d, pct in sorted(cumulative_by_days_ago.items(), reverse=True)
    ]
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchall.return_value = rows
    return {r["label"]: r for r in get_trailing_returns(conn)}


class TestTrailingReturns(unittest.TestCase):
    def test_each_horizon_is_measured_from_its_own_start(self):
        rows = _returns({400: "0", 365: "20", 91: "40", 30: "47", 0: "50"})
        self.assertAlmostEqual(float(rows["1 month"]["portfolio_return_pct"]), (1.50 / 1.47 - 1) * 100)
        self.assertAlmostEqual(float(rows["3 months"]["portfolio_return_pct"]), (1.50 / 1.40 - 1) * 100)
        self.assertAlmostEqual(float(rows["1 year"]["portfolio_return_pct"]), 25.0)

    def test_a_losing_month_in_a_winning_fund_is_negative(self):
        rows = _returns({30: "60", 0: "50"})
        self.assertLess(rows["1 month"]["portfolio_return_pct"], 0)

    def test_horizon_longer_than_the_fund_has_no_number(self):
        row = _returns({40: "0", 30: "1", 0: "2"})["1 year"]
        self.assertFalse(row["has_history"])
        self.assertIsNone(row["portfolio_return_pct"])

    def test_uses_the_last_snapshot_before_a_weekend(self):
        self.assertTrue(_returns({33: "10", 0: "21"})["1 month"]["has_history"])

    def test_does_not_label_a_four_month_return_as_one_month(self):
        self.assertFalse(_returns({120: "10", 0: "21"})["1 month"]["has_history"])

    def test_missing_cumulative_return_is_not_guessed(self):
        self.assertIsNone(_returns({30: None, 0: "5"})["1 month"]["portfolio_return_pct"])

    def test_no_snapshots(self):
        self.assertFalse(any(r["has_history"] for r in _returns({}).values()))


if __name__ == "__main__":
    unittest.main()
