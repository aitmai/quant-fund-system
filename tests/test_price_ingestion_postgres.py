"""Price ingestion against a real Postgres, driven by a simulated market.

The bugs these cover live between the SQL, the clock and the provider, so
mocking any one of them would hide them.
"""

import random
import unittest
from datetime import date, datetime, time, timedelta, timezone
from unittest.mock import patch

import psycopg2

from src import market_calendar
from src.ingestion import budget, price_ingestion
from src.market_calendar import MARKET_TZ, trading_days
from src.providers.price_provider_base import PriceBar, PriceProviderError
from tests.postgres_case import PostgresTestCase

HISTORY_START = date(2025, 9, 2)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class SimulatedMarket:
    """A provider that knows only what had happened by `now`."""

    def __init__(self):
        self.now = None
        self.splits = {}          # {ticker: (ex_date, ratio)}
        self.unavailable = set()  # sessions no provider has a bar for
        self.fail_from = None     # start dates on or before this fail
        self.extra_bars = []      # appended to every response, whatever was asked for
        self.requests = []

    def close(self, day):
        return 100.0 + (day - HISTORY_START).days * 0.1

    def adj_close(self, ticker, day):
        ex_date, ratio = self.splits.get(ticker, (date.max, 1))
        return self.close(day) / ratio if day < ex_date <= self.now.date() else self.close(day)

    def fetch(self, conn, ticker, start, end):
        self.requests.append((ticker, start))
        if self.fail_from and start <= self.fail_from:
            raise PriceProviderError("rate limit")
        bars = []
        for day in trading_days(start, end):
            opened = datetime.combine(day, time(9, 30), MARKET_TZ)
            if self.now < opened or day in self.unavailable:
                continue
            trading = self.now < datetime.combine(day, time(16), MARKET_TZ)
            close = self.close(day) * (0.9 if trading else 1)
            adj_close = close if trading else self.adj_close(ticker, day)
            bars.append(PriceBar(ticker, day, close, close, close, close, adj_close, 1000))
        if not bars:
            raise PriceProviderError(f"no rows for {ticker}")
        return bars + self.extra_bars, "simulated"


class PriceIngestionTestCase(PostgresTestCase):
    def setUp(self):
        self.market = market = SimulatedMarket()

        class SimulatedClockCursor(psycopg2.extensions.cursor):
            def execute(self, query, params=None):
                if isinstance(query, str) and market.now:
                    query = query.replace("NOW()", f"TIMESTAMPTZ '{market.now.isoformat()}'")
                    query = query.replace("CURRENT_DATE", f"DATE '{market.now.date()}'")
                return super().execute(query, params)

        self.cursor_factory = SimulatedClockCursor
        super().setUp()

    def add_ticker(self, ticker, through=None, missing=()):
        """An active ticker, optionally with correct history already stored."""
        self.query("INSERT INTO universe (ticker) VALUES (%s)", (ticker,))
        if through is None:
            return
        for day in trading_days(HISTORY_START, through):
            if day not in missing:
                self.query(
                    "INSERT INTO price_history (ticker, date, close, adj_close) VALUES (%s, %s, %s, %s)",
                    (ticker, day, self.market.close(day), self.market.close(day)),
                )
        self.query(
            """INSERT INTO ingestion_state (ticker, data_type, last_fetched_date, fetch_status, last_attempt_at)
               VALUES (%s, 'price', %s, 'complete', %s)""",
            (ticker, through, datetime.combine(through, time(23), timezone.utc)),
        )

    def run_at(self, now):
        self.market.now = now

        class SimulatedDate(date):
            @classmethod
            def today(cls):
                return date(now.year, now.month, now.day)

        with patch.object(price_ingestion, "date", SimulatedDate), \
                patch.object(budget, "date", SimulatedDate), \
                patch.object(price_ingestion, "fetch_with_fallback", self.market.fetch), \
                patch.object(price_ingestion, "last_completed_session",
                             lambda: market_calendar.last_completed_session(now), create=True), \
                patch.object(price_ingestion.time, "sleep"):
            return price_ingestion.run(self.conn)

    def stored_through(self, ticker):
        return self.query("SELECT MAX(date) FROM price_history WHERE ticker = %s", (ticker,))[0][0]

    def assert_complete(self, ticker, start, end):
        """Every session stored, at its final close, and nothing else."""
        rows = self.query(
            "SELECT date, close FROM price_history WHERE ticker = %s AND date >= %s ORDER BY date", (ticker, start))
        self.assertEqual([day for day, _ in rows], trading_days(start, end))
        for day, close in rows:
            self.assertAlmostEqual(float(close), self.market.close(day), msg=str(day))


class TestNoSessionIsLost(PriceIngestionTestCase):
    def test_overnight_run_does_not_skip_the_next_session(self):
        # 00:17 UTC is the evening before in New York. The job used to record
        # the UTC date, a session that had not opened, as already fetched.
        self.add_ticker("AAA", through=date(2026, 11, 30))
        for day in range(2, 12):
            self.run_at(utc(2026, 12, day, 0, 17))
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 10))

    def test_run_during_trading_stores_no_unfinished_bar(self):
        self.add_ticker("AAA", through=date(2026, 11, 30))
        for day in range(2, 12):
            self.run_at(utc(2026, 12, day, 15, 17))
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 10))

    def test_holiday_and_early_close_week(self):
        self.add_ticker("AAA", through=date(2026, 11, 20))
        for day in range(23, 31):
            self.run_at(utc(2026, 11, day, 23, 17))
        self.assert_complete("AAA", HISTORY_START, date(2026, 11, 30))
        self.assertEqual(self.query("SELECT retry_count FROM ingestion_state"), [(0,)])

    def test_irregular_schedule_with_too_small_a_budget(self):
        # Production in miniature: runs start at unpredictable times, some
        # never start, and the budget covers only 80% of the tickers a day.
        self.query("UPDATE ingestion_config SET daily_budget = 8 WHERE data_type = 'price'")
        tickers = [f"T{i}" for i in range(10)]
        for ticker in tickers:
            self.add_ticker(ticker, through=date(2026, 9, 30))
        rng = random.Random(7)
        now = utc(2026, 10, 1, 0, 17)
        while now < utc(2026, 12, 1):
            self.run_at(now)
            now += timedelta(hours=rng.uniform(1, 12))
        for ticker in tickers:
            self.assert_complete(ticker, HISTORY_START, self.stored_through(ticker))
            self.assertGreaterEqual(self.stored_through(ticker), date(2026, 11, 25))

    def test_rerun_with_nothing_new_makes_no_requests(self):
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.run_at(utc(2026, 12, 3, 0, 17))
        self.market.requests.clear()
        self.run_at(utc(2026, 12, 3, 1, 17))
        self.assertEqual(self.market.requests, [])

    def test_late_bar_is_asked_for_again_but_not_every_hour(self):
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.market.unavailable = {date(2026, 12, 2)}
        self.run_at(utc(2026, 12, 3, 0, 17))
        self.market.unavailable = set()

        self.market.requests.clear()
        self.run_at(utc(2026, 12, 3, 1, 17))
        self.assertEqual(self.market.requests, [])
        self.run_at(utc(2026, 12, 3, 7, 17))
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 2))

    def test_yahoo_response_quirks_are_not_stored(self):
        # All three seen from Yahoo: a live bar past the requested range, a
        # repeated date, and an empty close.
        def bar(day, close):
            return PriceBar("AAA", day, close, close, close, close, close, 1000)

        newest = date(2026, 12, 2)
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.market.extra_bars = [
            bar(newest, self.market.close(newest)), bar(newest, None), bar(date(2026, 12, 3), 1.0)]
        self.run_at(utc(2026, 12, 3, 15, 17))
        self.assert_complete("AAA", HISTORY_START, newest)


class TestExistingDamageIsRepaired(PriceIngestionTestCase):
    def test_missing_sessions_are_refilled_in_one_request(self):
        lost = trading_days(date(2026, 9, 1), date(2026, 11, 30))[::2]
        self.add_ticker("AAA", through=date(2026, 12, 1), missing=lost)

        summary = self.run_at(utc(2026, 12, 3, 0, 17))

        self.assertEqual(summary["reloaded"], 1)
        self.assertEqual(len(self.market.requests), 1)
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 2))

    def test_repair_happens_once(self):
        self.add_ticker("AAA", through=date(2026, 12, 1), missing=trading_days(date(2026, 9, 1), date(2026, 9, 30)))
        self.run_at(utc(2026, 12, 3, 0, 17))
        self.assertEqual(self.run_at(utc(2026, 12, 4, 0, 17))["reloaded"], 0)

    def test_unfillable_gap_does_not_reload_every_day(self):
        # e.g. an unscheduled market closure this calendar does not know about.
        closed = date(2026, 11, 17)
        self.market.unavailable = {closed}
        self.add_ticker("AAA", through=date(2026, 12, 1), missing=[closed])
        self.assertEqual(self.run_at(utc(2026, 12, 3, 0, 17))["reloaded"], 0)

    def test_empty_closes_left_by_the_old_code_are_refilled(self):
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.query("UPDATE price_history SET close = NULL, adj_close = NULL WHERE date >= '2026-11-16'")
        self.assertEqual(self.run_at(utc(2026, 12, 3, 0, 17))["succeeded"], 1)
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 2))

    def test_empty_closes_count_as_gaps(self):
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.query("UPDATE price_history SET close = NULL WHERE date BETWEEN '2026-10-05' AND '2026-10-09'")
        self.assertEqual(self.run_at(utc(2026, 12, 3, 0, 17))["reloaded"], 1)
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 2))

    def test_unfinished_bar_left_by_the_old_code_is_corrected(self):
        self.add_ticker("AAA", through=date(2026, 12, 2))
        self.query("UPDATE price_history SET close = 1, adj_close = 1 WHERE date = '2026-12-02'")
        self.query("UPDATE ingestion_state SET fetch_status = 'pending'")
        summary = self.run_at(utc(2026, 12, 2, 18, 0))  # Dec 2 is still trading
        self.assertEqual(summary["failed"], 0)
        self.run_at(utc(2026, 12, 3, 1, 0))
        self.assert_complete("AAA", HISTORY_START, date(2026, 12, 2))


class TestSplitsAndDividends(PriceIngestionTestCase):
    def adj_closes(self, ticker):
        rows = self.query("SELECT date, adj_close FROM price_history WHERE ticker = %s ORDER BY date", (ticker,))
        return {day: float(value) for day, value in rows}

    def assert_adjusted_like_provider(self, ticker):
        for day, value in self.adj_closes(ticker).items():
            self.assertAlmostEqual(value, self.market.adj_close(ticker, day), msg=str(day))

    def test_restated_history_is_reloaded(self):
        for name, ratio in (("split", 10), ("reverse split", 0.125), ("dividend", 1.005)):
            with self.subTest(name):
                ticker = name.upper().replace(" ", "")
                self.add_ticker(ticker, through=date(2026, 12, 1))
                self.market.splits[ticker] = (date(2026, 12, 2), ratio)
        summary = self.run_at(utc(2026, 12, 3, 0, 17))
        self.assertEqual(summary["reloaded"], 3)
        for ticker in self.market.splits:
            self.assert_adjusted_like_provider(ticker)
        self.assertEqual(self.query("SELECT calls_used FROM ingestion_daily_usage"), [(6,)])

    def test_history_is_reloaded_when_the_basis_cannot_be_checked(self):
        # The provider leaves out the one bar a split would show up in.
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.market.splits["AAA"] = (date(2026, 12, 2), 10)
        self.market.unavailable = {date(2026, 12, 1)}
        self.assertEqual(self.run_at(utc(2026, 12, 3, 0, 17))["reloaded"], 1)
        stored = self.adj_closes("AAA")
        self.assertAlmostEqual(stored[date(2026, 11, 30)], self.market.adj_close("AAA", date(2026, 11, 30)))

    def test_failed_reload_writes_nothing_and_is_retried(self):
        self.add_ticker("AAA", through=date(2026, 12, 1))
        self.market.splits["AAA"] = (date(2026, 12, 2), 10)
        before = self.adj_closes("AAA")

        self.market.fail_from = HISTORY_START
        self.assertEqual(self.run_at(utc(2026, 12, 3, 0, 17))["failed"], 1)
        self.assertEqual(self.adj_closes("AAA"), before)

        self.market.fail_from = None
        self.assertEqual(self.run_at(utc(2026, 12, 3, 1, 17))["reloaded"], 1)
        self.assert_adjusted_like_provider("AAA")


if __name__ == "__main__":
    unittest.main()
