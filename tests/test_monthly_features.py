import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd

from src.scoring import monthly_features
from src.scoring.monthly_features import FEATURE_COLUMNS, trailing_month_features


def _scores(rows):
    """rows: (ticker, score_date, momentum_z) — other factors fixed at 0."""
    return pd.DataFrame(
        [{"ticker": t, "score_date": d, "momentum_z": m, "quality_z": 0.0, "value_z": 0.0, "lowvol_z": 0.0}
         for t, d, m in rows]
    )


def _weekdays(start, end):
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


class TestTrailingMonthFeatures(unittest.TestCase):
    def test_first_trading_day_of_a_month_still_averages_a_full_month(self):
        # The bug this replaces: on 2026-03-02 (first weekday of March) the
        # calendar-month feature was that ONE day's score. A spike that day
        # (momentum_z = 3.0 after a month at 0.0) must be one day of ~21.
        days = _weekdays(date(2026, 2, 3), date(2026, 3, 2))
        rows = [("AAA", d, 3.0 if d == date(2026, 3, 2) else 0.0) for d in days]

        out = trailing_month_features(_scores(rows), date(2026, 3, 2))

        row = out.iloc[0]
        self.assertEqual(row["n_score_dates"], len(days))
        self.assertAlmostEqual(row["momentum_z"], 3.0 / len(days), places=9)
        self.assertEqual(row["window_start"], date(2026, 2, 3))
        self.assertEqual(row["window_end"], date(2026, 3, 2))

    def test_span_is_the_same_early_and_late_in_the_month(self):
        days = _weekdays(date(2026, 1, 1), date(2026, 3, 31))
        scores = _scores([("AAA", d, 0.0) for d in days])

        early = trailing_month_features(scores, date(2026, 3, 2)).iloc[0]["n_score_dates"]
        late = trailing_month_features(scores, date(2026, 3, 31)).iloc[0]["n_score_dates"]

        self.assertGreaterEqual(min(early, late), 20)
        self.assertLessEqual(abs(early - late), 2)

    def test_window_anchors_on_latest_score_date_not_as_of_date(self):
        # as_of on a Sunday: the latest score is Friday's, and the month
        # ends there.
        rows = [("AAA", date(2026, 2, 6), 1.0), ("AAA", date(2026, 3, 6), 2.0)]

        out = trailing_month_features(_scores(rows), date(2026, 3, 8))

        self.assertEqual(out.iloc[0]["window_end"], date(2026, 3, 6))
        self.assertEqual(out.iloc[0]["n_score_dates"], 1)  # Feb 6 is exactly a month back: excluded
        self.assertAlmostEqual(out.iloc[0]["momentum_z"], 2.0)

    def test_scores_after_as_of_date_are_ignored(self):
        rows = [("AAA", date(2026, 3, 2), 1.0), ("AAA", date(2026, 3, 3), 9.0)]

        out = trailing_month_features(_scores(rows), date(2026, 3, 2))

        self.assertAlmostEqual(out.iloc[0]["momentum_z"], 1.0)

    def test_only_tickers_scored_on_the_latest_date_are_ranked(self):
        # OLD left the universe on Feb 20 and is no longer scored.
        rows = [
            ("AAA", date(2026, 2, 20), 0.0), ("OLD", date(2026, 2, 20), 5.0),
            ("AAA", date(2026, 3, 2), 0.0),
        ]

        out = trailing_month_features(_scores(rows), date(2026, 3, 2))

        self.assertEqual(list(out["ticker"]), ["AAA"])

    def test_missing_factor_values_are_skipped_like_sql_avg(self):
        df = _scores([("AAA", date(2026, 3, 2), 1.0), ("AAA", date(2026, 3, 3), None)])

        out = trailing_month_features(df, date(2026, 3, 3))

        self.assertAlmostEqual(out.iloc[0]["momentum_z"], 1.0)

    def test_decimal_values_from_psycopg2_become_floats(self):
        df = _scores([("AAA", date(2026, 3, 2), Decimal("1.5"))])

        out = trailing_month_features(df, date(2026, 3, 2))

        self.assertIsInstance(out.iloc[0]["momentum_z"], float)
        self.assertAlmostEqual(out.iloc[0]["momentum_z"], 1.5)

    def test_no_scores_on_or_before_as_of_date_returns_empty_frame_with_columns(self):
        for df in (_scores([]), _scores([("AAA", date(2026, 3, 3), 1.0)])):
            out = trailing_month_features(df, date(2026, 3, 2))
            self.assertTrue(out.empty)
            for col in ("ticker", *FEATURE_COLUMNS):
                self.assertIn(col, out.columns)


class TestFetchTrailingMonthFeatures(unittest.TestCase):
    def test_reads_enough_history_and_nothing_after_as_of_date(self):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = [("AAA", date(2026, 3, 2), 1.0, 0.0, 0.0, 0.0)]
        conn.cursor.return_value.__enter__.return_value = cursor
        as_of = date(2026, 3, 2)

        out = monthly_features.fetch_trailing_month_features(conn, as_of)

        sql, params = cursor.execute.call_args[0]
        self.assertIn("score_date <= %s", sql)
        self.assertEqual(sql.count("%s"), len(params))
        self.assertEqual(params, [as_of, as_of, monthly_features.TRAILING_FETCH_DAYS])
        self.assertGreater(monthly_features.TRAILING_FETCH_DAYS, 31)
        self.assertEqual(list(out["ticker"]), ["AAA"])


if __name__ == "__main__":
    unittest.main()
