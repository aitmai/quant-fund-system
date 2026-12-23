import unittest
from datetime import date
from unittest.mock import patch

from src.market_calendar import trading_days
from src.scoring import price_health
from tests.postgres_case import PostgresTestCase

LATEST = date(2026, 12, 18)
CHECKED_THROUGH = date(2026, 12, 16)  # two sessions earlier


@patch.object(price_health, "last_completed_session", lambda: LATEST)
class TestPriceHealth(PostgresTestCase):
    def add_ticker(self, ticker, start=date(2025, 9, 2), through=LATEST, missing=(), active=True):
        self.query("INSERT INTO universe (ticker, is_active) VALUES (%s, %s)", (ticker, active))
        for day in trading_days(start, through) if start else ():
            if day not in missing:
                self.query("INSERT INTO price_history (ticker, date, close) VALUES (%s, %s, 1)", (ticker, day))

    def measure(self, score_date=None):
        health = price_health.measure_price_history(self.conn, score_date)
        return health.complete, health.total

    def test_complete_history_passes(self):
        self.add_ticker("AAA")
        health = price_health.check_price_history(self.conn)
        self.assertEqual((health.complete, health.total), (1, 1))
        self.assertEqual(health.checked_through, CHECKED_THROUGH)

    def test_every_second_session_missing_stops_scoring(self):
        # What production looked like: recent prices present, gaps behind them.
        lost = trading_days(date(2026, 8, 3), date(2026, 12, 15))[::2]
        self.add_ticker("AAA", missing=lost)
        with self.assertRaisesRegex(price_health.IncompletePriceHistoryError, "0/1 active tickers"):
            price_health.check_price_history(self.conn)

    def test_rows_without_a_close_do_not_count(self):
        self.add_ticker("AAA")
        self.query("UPDATE price_history SET close = NULL WHERE date BETWEEN '2026-10-05' AND '2026-10-09'")
        self.assertEqual(self.measure(), (0, 1))

    def test_two_sessions_behind_is_late_not_missing(self):
        self.add_ticker("AAA", through=CHECKED_THROUGH)
        self.assertEqual(self.measure(), (1, 1))

    def test_stalled_ingestion_is_detected(self):
        self.add_ticker("AAA", through=date(2026, 12, 9))
        self.assertEqual(self.measure(), (0, 1))

    def test_recent_listing_is_judged_from_its_first_bar(self):
        self.add_ticker("NEW", start=date(2026, 11, 2))
        self.assertEqual(self.measure(), (1, 1))

    def test_ticker_with_no_prices_is_incomplete(self):
        self.add_ticker("AAA", start=None)
        self.assertEqual(self.measure(), (0, 1))

    def test_inactive_tickers_are_ignored(self):
        self.add_ticker("OLD", start=None, active=False)
        self.assertEqual(self.measure(), (0, 0))
        price_health.check_price_history(self.conn)

    def test_past_score_date_is_checked_as_of_that_date(self):
        self.add_ticker("AAA", through=date(2026, 12, 4))
        self.assertEqual(self.measure(), (0, 1))
        self.assertEqual(self.measure(score_date=date(2026, 12, 4)), (1, 1))


class TestThreshold(unittest.TestCase):
    def check(self, complete, total):
        health = price_health.PriceHealth(total=total, complete=complete, checked_through=CHECKED_THROUGH)
        with patch.object(price_health, "measure_price_history", return_value=health):
            return price_health.check_price_history(conn=None)

    def test_a_few_incomplete_tickers_are_tolerated(self):
        self.check(complete=95, total=100)

    def test_below_the_threshold_raises(self):
        with self.assertRaises(price_health.IncompletePriceHistoryError):
            self.check(complete=94, total=100)


if __name__ == "__main__":
    unittest.main()
