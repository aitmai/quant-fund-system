import unittest
from datetime import date

from src.scoring.monthly_features import fetch_monthly_labels


class _FakeCursor:
    def __init__(self, rows, columns):
        self._rows = rows
        self.description = [(col,) for col in columns]

    def execute(self, query, params):
        pass

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, rows, columns=("ticker", "month", "forward_return_pct")):
        self._rows = rows
        self._columns = columns

    def cursor(self):
        return _FakeCursor(self._rows, self._columns)


class TestFetchMonthlyLabels(unittest.TestCase):
    def test_null_forward_returns_are_dropped_not_labeled_zero(self):
        rows = [
            ("AAPL", date(2026, 1, 1), 0.10),
            ("MSFT", date(2026, 1, 1), 0.05),
            ("NULLCO", date(2026, 1, 1), None),
        ]
        df = fetch_monthly_labels(_FakeConn(rows), as_of_date=date(2026, 1, 31))
        self.assertNotIn("NULLCO", df["ticker"].values)
        self.assertEqual(len(df), 2)

    def test_all_null_returns_empty_dataframe(self):
        rows = [
            ("NULL1", date(2026, 1, 1), None),
            ("NULL2", date(2026, 1, 1), float("nan")),
        ]
        df = fetch_monthly_labels(_FakeConn(rows), as_of_date=date(2026, 1, 31))
        self.assertTrue(df.empty)
        self.assertIn("outperform_label", df.columns)

    def test_empty_query_returns_empty_dataframe(self):
        df = fetch_monthly_labels(_FakeConn([]), as_of_date=date(2026, 1, 31))
        self.assertTrue(df.empty)
        self.assertIn("outperform_label", df.columns)

    def test_top_decile_is_cross_sectional_per_month(self):
        jan = [(f"T{i}", date(2026, 1, 1), 0.50 + i * 0.01) for i in range(10)]
        feb = [(f"F{i}", date(2026, 2, 1), -0.10 + i * 0.01) for i in range(10)]
        df = fetch_monthly_labels(_FakeConn(jan + feb), as_of_date=date(2026, 2, 28))
        winners = set(df.loc[df["outperform_label"] == 1, "ticker"])
        self.assertEqual(winners, {"T8", "T9", "F8", "F9"})



if __name__ == "__main__":
    unittest.main()
