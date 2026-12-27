"""
Tests for src/gui/queries.py SQL correctness — as opposed to test_gui.py,
which mocks every queries function away entirely to test routing/templates.
These verify the actual SQL text/params sent to the database for logic
that's easy to get subtly wrong (like deduplication), since a wrong
result here wouldn't show up as a crash — it would just silently return
the wrong (but plausible-looking) row.
"""

import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

from src.gui import queries


class TestGetLatestFactorScores(unittest.TestCase):
    """CONFIRMED (2026-07-14): factor_scores' PRIMARY KEY is (ticker,
    score_date, run_id) — multiple manual re-runs on the same score_date
    (common while iterating on Phase 2) create multiple rows per ticker.
    run_id is a random UUID, not chronologically sortable, so the OLD
    query (`WHERE score_date = MAX(score_date)`, no further dedup) could
    return several rows for the same ticker mixed with stale data from
    earlier same-day runs. Verifies the fix: joins to job_runs (which has
    start_time) and keeps only the most-recent run per ticker."""

    def _fake_conn(self, rows=None):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = rows or []
        conn.cursor.return_value.__enter__.return_value = cursor
        return conn, cursor

    def test_query_deduplicates_by_latest_run_per_ticker(self):
        conn, cursor = self._fake_conn()
        queries.get_latest_factor_scores(conn, limit=25)

        executed_sql = cursor.execute.call_args[0][0]
        executed_params = cursor.execute.call_args[0][1]

        self.assertIn("ROW_NUMBER()", executed_sql)
        self.assertIn("PARTITION BY fs.ticker", executed_sql)
        self.assertIn("JOIN job_runs", executed_sql)
        self.assertIn("WHERE rn = 1", executed_sql)
        self.assertEqual(executed_params, (25,))

    def test_default_limit_is_25(self):
        conn, cursor = self._fake_conn()
        queries.get_latest_factor_scores(conn)
        self.assertEqual(cursor.execute.call_args[0][1], (25,))


class TestGetTrailingReturns(unittest.TestCase):
    """CONFIRMED (2026-12-27): the Returns screen showed the same
    since-inception cumulative return in every populated horizon row —
    a 1-month row displayed the fund's entire track-record return.
    DESIGN.md §11.2 asks for the portfolio return "over the same
    window" for each horizon, sampled at each trailing horizon relative
    to today. These tests pin the window-return math, the
    insufficient-history rule, and the single-query read pattern."""

    def _fake_conn(self, rows):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = rows
        conn.cursor.return_value.__enter__.return_value = cursor
        return conn, cursor

    def _snapshots(self):
        """Four snapshots whose cumulative returns make each horizon's
        window return hand-checkable, and whose first date (~400 days
        ago) sits inside the 1/3/6-month and 1-year windows but well
        inside the 5/10/20-year ones (which must report insufficient
        history). Dates are relative to today so the test doesn't rot."""
        today = date.today()
        return [
            {"snapshot_date": today - timedelta(days=400), "cumulative_return_pct": Decimal("0.00")},
            {"snapshot_date": today - timedelta(days=120), "cumulative_return_pct": Decimal("10.00")},
            {"snapshot_date": today - timedelta(days=40), "cumulative_return_pct": Decimal("20.00")},
            {"snapshot_date": today - timedelta(days=2), "cumulative_return_pct": Decimal("32.00")},
        ]

    def test_each_horizon_returns_its_own_window_return_not_since_inception(self):
        conn, _ = self._fake_conn(self._snapshots())
        rows = queries.get_trailing_returns(conn)
        by_label = {r["label"]: r for r in rows}

        # 1-month window: start snapshot is the one 40 days ago (cum
        # 20%), latest is 32% -> (1.32 / 1.20 - 1) * 100 = 10%, NOT the
        # since-inception 32% the old code showed for every row.
        one_month = by_label["1 month"]
        self.assertTrue(one_month["has_history"])
        self.assertAlmostEqual(one_month["portfolio_return_pct"], 10.0, places=6)

        # 3-month window starts at the 120-day-old snapshot (cum 10%):
        # (1.32 / 1.10 - 1) * 100 = 20% — a DIFFERENT number from the
        # 1-month row, which is the whole point of the table.
        three_month = by_label["3 months"]
        self.assertTrue(three_month["has_history"])
        self.assertAlmostEqual(three_month["portfolio_return_pct"], 20.0, places=6)

        # 6-month and 1-year windows start at the first snapshot
        # (cum 0%): full since-inception return 32% — legitimately, not
        # by defaulting every horizon to it.
        for label in ("6 months", "1 year"):
            self.assertTrue(by_label[label]["has_history"])
            self.assertAlmostEqual(by_label[label]["portfolio_return_pct"], 32.0, places=6)

    def test_horizons_beyond_track_record_report_insufficient_history(self):
        conn, _ = self._fake_conn(self._snapshots())
        rows = queries.get_trailing_returns(conn)
        by_label = {r["label"]: r for r in rows}

        for label in ("5 years", "10 years", "20 years"):
            self.assertFalse(by_label[label]["has_history"], label)
            self.assertIsNone(by_label[label]["portfolio_return_pct"], label)

    def test_benchmark_always_none_until_sp500_series_exists(self):
        conn, _ = self._fake_conn(self._snapshots())
        for r in queries.get_trailing_returns(conn):
            self.assertIsNone(r["benchmark_return_pct"], r["label"])

    def test_reads_the_whole_series_in_one_query(self):
        """One query for the snapshot series, then in-memory binary
        search per horizon — no per-horizon round trips."""
        conn, cursor = self._fake_conn(self._snapshots())
        queries.get_trailing_returns(conn)
        self.assertEqual(cursor.execute.call_count, 1)
        sql = cursor.execute.call_args[0][0]
        self.assertIn("FROM portfolio_snapshots", sql)
        self.assertIn("ORDER BY snapshot_date ASC", sql)

    def test_empty_snapshots_table_reports_no_history_for_every_horizon(self):
        conn, cursor = self._fake_conn([])
        rows = queries.get_trailing_returns(conn)
        self.assertEqual(len(rows), len(queries.TRAILING_HORIZONS))
        for r in rows:
            self.assertFalse(r["has_history"], r["label"])
            self.assertIsNone(r["portfolio_return_pct"], r["label"])
        self.assertEqual(cursor.execute.call_count, 1)

    def test_decimal_cumulative_returns_do_not_leak_into_arithmetic(self):
        """psycopg2 returns NUMERIC as decimal.Decimal; the window math
        must cast at the boundary or float/Decimal arithmetic raises
        TypeError — the same failure mode test_data_fetch.py guards on
        the price panel."""
        conn, _ = self._fake_conn(self._snapshots())
        for r in queries.get_trailing_returns(conn):
            if r["portfolio_return_pct"] is not None:
                self.assertIsInstance(r["portfolio_return_pct"], float, r["label"])


if __name__ == "__main__":
    unittest.main()
