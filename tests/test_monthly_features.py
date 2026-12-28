import os
import unittest
from datetime import date

import psycopg2

from src.scoring import monthly_features


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to run Postgres tests")
class TestFetchMonthlyLabels(unittest.TestCase):
    def setUp(self):
        self.conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
        self.addCleanup(self.conn.close)
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE TEMP TABLE price_history (ticker TEXT, date DATE);
                CREATE TEMP TABLE training_labels (
                    ticker TEXT, score_date DATE, horizon_trading_days INT, forward_return_pct NUMERIC
                );
                INSERT INTO price_history VALUES
                    ('AAA', '2026-01-02'), ('AAA', '2026-01-05'), ('AAA', '2026-01-07'),
                    ('BBB', '2026-01-02'), ('BBB', '2026-01-05'), ('BBB', '2026-01-06');
            """)

    def test_filters_before_monthly_average_and_rank(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO training_labels VALUES
                    ('AAA', '2026-01-02', 1, 2),
                    ('AAA', '2026-01-05', 1, 10),
                    ('BBB', '2026-01-05', 1, 4)
            """)

        # AAA's second return would lift its mean above BBB's, but AAA
        # didn't trade on the 6th. BBB's return is known that day.
        labels = monthly_features.fetch_monthly_labels(self.conn, date(2026, 1, 6), months_back=1)
        by_ticker = labels.set_index("ticker")
        self.assertEqual(by_ticker.loc["AAA", "forward_return_pct"], 2)
        self.assertEqual(by_ticker["outperform_label"].to_dict(), {"AAA": 0, "BBB": 1})

    def test_weekend_score_counts_each_horizon_from_friday(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO training_labels VALUES
                    ('AAA', '2026-01-04', 1, 2),
                    ('AAA', '2026-01-04', 2, 10)
            """)

        fetch = monthly_features.fetch_monthly_labels
        self.assertTrue(fetch(self.conn, date(2026, 1, 4)).empty)
        self.assertEqual(fetch(self.conn, date(2026, 1, 5))["forward_return_pct"].tolist(), [2])
        self.assertEqual(fetch(self.conn, date(2026, 1, 7))["forward_return_pct"].tolist(), [6])

    def test_missing_start_price_excludes_label(self):
        with self.conn.cursor() as cur:
            cur.execute("INSERT INTO training_labels VALUES ('AAA', '2026-01-01', 1, 2)")

        labels = monthly_features.fetch_monthly_labels(self.conn, date(2026, 1, 7))
        self.assertTrue(labels.empty)
