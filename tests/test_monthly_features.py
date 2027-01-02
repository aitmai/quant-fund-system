import sqlite3
import unittest
from contextlib import contextmanager
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd

from src.scoring import compute_labels, monthly_features
from src.scoring.monthly_features import build_monthly_dataset, label_monthly_features

JAN = date(2026, 1, 1)
FIRST_MONDAY = date(2026, 1, 5)
LAST_MONDAY = date(2026, 1, 26)


def _features(tickers, feature_date=LAST_MONDAY):
    return pd.DataFrame({
        "ticker": tickers,
        "month": [JAN] * len(tickers),
        "feature_date": [feature_date] * len(tickers),
        "momentum_z": 0.0, "quality_z": 0.0, "value_z": 0.0, "lowvol_z": 0.0,
    })


def _labels(rows):
    return pd.DataFrame(rows, columns=["ticker", "score_date", "forward_return_pct"])


class TestLabelMonthlyFeatures(unittest.TestCase):
    def test_label_starts_on_the_last_feature_date_not_an_earlier_week(self):
        # A rallied right after week 1 and was flat from the feature date.
        labels = _labels([
            ("A", FIRST_MONDAY, 50.0), ("A", LAST_MONDAY, 0.0),
            ("B", FIRST_MONDAY, 0.0), ("B", LAST_MONDAY, 5.0),
        ])
        result = label_monthly_features(_features(["A", "B"]), labels).set_index("ticker")

        self.assertEqual(result.loc["A", "forward_return_pct"], 0.0)
        self.assertEqual(result.loc["A", "outperform_label"], 0)
        self.assertEqual(result.loc["B", "outperform_label"], 1)

    def test_month_is_dropped_when_only_an_earlier_week_has_a_label(self):
        labels = _labels([("A", FIRST_MONDAY, 50.0)])
        self.assertTrue(label_monthly_features(_features(["A"]), labels).empty)

    def test_top_decile_is_ranked_within_each_month(self):
        tickers = [f"T{i}" for i in range(10)]
        labels = _labels([(t, LAST_MONDAY, float(i)) for i, t in enumerate(tickers)])
        result = label_monthly_features(_features(tickers), labels)
        # pct rank >= 0.90 keeps the top two of ten (0.9 and 1.0).
        self.assertEqual(result[result["outperform_label"] == 1]["ticker"].tolist(), ["T8", "T9"])

    def test_decimal_like_and_missing_returns_are_handled(self):
        labels = _labels([("A", LAST_MONDAY, "1.5"), ("B", LAST_MONDAY, None)])
        result = label_monthly_features(_features(["A", "B"]), labels)
        self.assertEqual(result["ticker"].tolist(), ["A"])


class _SqliteConn:
    """Just enough of a psycopg2 connection to run the cutoff query for real."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE price_history (ticker, date, close)")
        self.db.execute(
            "CREATE TABLE training_labels (ticker, score_date, horizon_trading_days, forward_return_pct)"
        )

    @contextmanager
    def cursor(self):
        cursor = self.db.cursor()

        class Cursor:
            description = None

            def execute(self, query, params):
                cursor.execute(query.replace("%s", "?"), [str(p) if isinstance(p, date) else p for p in params])
                self.description = cursor.description

            def fetchall(self):
                return cursor.fetchall()

        yield Cursor()


class TestFetchClosedLabels(unittest.TestCase):
    HORIZON = 5

    def setUp(self):
        self.conn = _SqliteConn()
        days = [date(2026, 1, 1) + timedelta(days=i) for i in range(40)]
        # FULL trades every day, GAPPY misses every third day, NEW has too little history.
        self.calendars = {"FULL": days, "GAPPY": [d for i, d in enumerate(days) if i % 3], "NEW": days[:3]}
        self.score_dates = days[::4]
        for ticker, calendar in self.calendars.items():
            self.conn.db.executemany(
                "INSERT INTO price_history VALUES (?, ?, 1.0)", [(ticker, str(d)) for d in calendar]
            )
            # Only labels compute_labels would really write, given the full history.
            self.conn.db.executemany(
                "INSERT INTO training_labels VALUES (?, ?, ?, 1.0)",
                [(ticker, str(d), h) for d in self._labelable(calendar, max(days)) for h in (self.HORIZON, 63)],
            )

    def _labelable(self, calendar, as_of):
        """Score dates compute_labels could label with only the prices known on as_of."""
        known = pd.DataFrame({"date": [d for d in calendar if d <= as_of]})
        known["price"] = 1.0
        return [
            d for d in self.score_dates
            if compute_labels._forward_return_for_ticker(known, d, self.HORIZON) is not None
        ]

    def _expected(self, as_of):
        return sorted(
            (ticker, str(d))
            for ticker, calendar in self.calendars.items()
            for d in self._labelable(calendar, as_of)
        )

    def test_returns_exactly_the_windows_that_had_ended_on_every_as_of_date(self):
        for offset in range(40):
            as_of = date(2026, 1, 1) + timedelta(days=offset)
            got = monthly_features.fetch_closed_labels(self.conn, as_of, horizon=self.HORIZON)
            self.assertEqual(sorted(zip(got["ticker"], got["score_date"])), self._expected(as_of), as_of)


class TestBuildMonthlyDataset(unittest.TestCase):
    @patch.object(monthly_features, "fetch_closed_labels")
    @patch.object(monthly_features, "fetch_monthly_features")
    def test_no_closed_labels_gives_an_empty_dataset_with_the_expected_columns(self, features, labels):
        features.return_value = _features(["A"])
        labels.return_value = _labels([])

        result = build_monthly_dataset(conn=None, as_of_date=LAST_MONDAY + timedelta(days=1))

        self.assertTrue(result.empty)
        self.assertIn("outperform_label", result.columns)


if __name__ == "__main__":
    unittest.main()
