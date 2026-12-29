import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from src.scoring import monthly_features


class _FakeCursor:
    def __init__(self, rows, columns):
        self._rows = rows
        self.description = [(c,) for c in columns]
        self.last_query = None
        self.last_params = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params):
        self.last_query = query
        self.last_params = params

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows, columns):
        self.cursor_obj = _FakeCursor(rows, columns)

    def cursor(self):
        return self.cursor_obj


class TestMonthlyFeatures(unittest.TestCase):
    def test_monthly_labels_are_binary_top_decile_per_month(self):
        month = date(2026, 1, 1)
        rows = [(f"T{i}", month, float(i + 1)) for i in range(10)]
        conn = _FakeConn(rows, ["ticker", "month", "forward_return_pct"])

        df = monthly_features.fetch_monthly_labels(conn, date(2026, 2, 1))

        self.assertEqual(set(df["outperform_label"].unique()), {0, 1})
        self.assertEqual(df.loc[df["ticker"] == "T9", "outperform_label"].iloc[0], 1)
        self.assertEqual(df.loc[df["ticker"] == "T0", "outperform_label"].iloc[0], 0)
        self.assertTrue(pd.api.types.is_integer_dtype(df["outperform_label"]))

    def test_monthly_labels_empty_has_int_column(self):
        conn = _FakeConn([], ["ticker", "month", "forward_return_pct"])
        df = monthly_features.fetch_monthly_labels(conn, date(2026, 2, 1))

        self.assertTrue(df.empty)
        self.assertTrue(pd.api.types.is_integer_dtype(df["outperform_label"]))

    def test_features_months_back_adds_sql_filter(self):
        rows = [("T0", date(2026, 1, 1), 0.1, 0.2, 0.3, 0.4)]
        cols = ["ticker", "month"] + monthly_features.FEATURE_COLUMNS
        conn = _FakeConn(rows, cols)

        df = monthly_features.fetch_monthly_features(
            conn, date(2026, 2, 1), months_back=3
        )

        self.assertEqual(list(df.columns), cols)
        self.assertIn("make_interval", conn.cursor_obj.last_query)
        self.assertEqual(conn.cursor_obj.last_params, [date(2026, 2, 1), date(2026, 2, 1), 3]) 

    def test_build_monthly_dataset_inner_joins_on_ticker_and_month(self):
        month = date(2026, 1, 1)
        f_df = pd.DataFrame(
            [
                ("A", month, 0.1, 0.2, 0.3, 0.4),
                ("B", month, 0.5, 0.6, 0.7, 0.8),
            ],
            columns=["ticker", "month"] + monthly_features.FEATURE_COLUMNS,
        )
        l_df = pd.DataFrame(
            [("A", month, 0.05, 1)],
            columns=["ticker", "month", "forward_return_pct", "outperform_label"],
        )

        with patch.object(
            monthly_features, "fetch_monthly_features", return_value=f_df
        ), patch.object(
            monthly_features, "fetch_monthly_labels", return_value=l_df
        ):
            merged = monthly_features.build_monthly_dataset(None, date(2026, 2, 1))

        self.assertEqual(list(merged["ticker"]), ["A"])
        self.assertIn("outperform_label", merged.columns)


if __name__ == "__main__":
    unittest.main()