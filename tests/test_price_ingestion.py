"""Maintenance fetches must keep a ticker's adj_close on one adjustment
basis when a split or dividend lands between two runs."""

import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

from src.ingestion import price_ingestion
from src.providers.price_provider_base import PriceBar
from tests.sqlite_pg import SqlitePriceDb

START = date(2026, 1, 5)
DAYS = [START + timedelta(days=i) for i in range(30)]


def bar(day, adj_close, close=None):
    close = adj_close if close is None else close
    return PriceBar("SPLT", day, close, close, close, close, adj_close, 1000)


class TestMaintenanceAdjustment(unittest.TestCase):
    def setUp(self):
        self.conn = SqlitePriceDb()
        self.addCleanup(self.conn.close)

    def ingest(self, last_fetched_date, provider_bars):
        """Runs the real ingestion loop for one ticker. The fake provider
        honours start_date, as the real ones do."""

        def fetch(conn, ticker, start_date, end_date):
            self.requested_start = start_date
            return [b for b in provider_bars if b.date >= start_date], "tiingo"

        self.job = MagicMock()
        with patch.multiple(
            price_ingestion,
            seed_new_tickers=MagicMock(),
            get_candidates=MagicMock(return_value=[("SPLT", last_fetched_date, 0)]),
            fetch_with_fallback=MagicMock(side_effect=fetch),
            mark_success=MagicMock(),
            mark_failure=MagicMock(),
            budget=MagicMock(remaining_ticker_budget=MagicMock(return_value=(10, ""))),
            time=MagicMock(),
        ):
            summary = price_ingestion.run(self.conn, self.job)
            self.fetch_calls = price_ingestion.fetch_with_fallback.call_count
        return summary

    def test_split_rescales_history_already_stored(self):
        self.conn.add_bars("SPLT", DAYS[:20], [1000.0] * 20, [1000.0] * 20)
        # 10-for-1 with ex-date DAYS[20]: the provider now reports every bar at 100.
        summary = self.ingest(DAYS[19], [bar(d, 100.0) for d in DAYS[:22]])

        self.assertEqual(summary["succeeded"], 1)
        self.assertEqual(self.conn.adj_closes("SPLT"), [100.0] * 22)
        self.assertEqual(self.fetch_calls, 1)  # Tiingo's free tier is ~50 requests/hour
        self.assertTrue(any("rescaled" in c.args[0] for c in self.job.note.call_args_list))

    def test_raw_close_keeps_its_as_traded_value(self):
        self.conn.add_bars("SPLT", DAYS[:20], [1000.0] * 20, [1000.0] * 20)
        self.ingest(DAYS[19], [bar(d, 100.0, close=1000.0 if d < DAYS[20] else 100.0) for d in DAYS[:22]])
        with self.conn.cursor() as cur:
            cur.execute("SELECT close FROM price_history ORDER BY date")
            self.assertEqual([r[0] for r in cur.fetchall()], [1000.0] * 20 + [100.0] * 2)

    def test_reverse_split_and_dividend_are_handled_the_same_way(self):
        for factor in (8.0, 0.995):
            with self.subTest(factor=factor):
                self.setUp()
                self.conn.add_bars("SPLT", DAYS[:20], [50.0] * 20, [50.0] * 20)
                self.ingest(DAYS[19], [bar(d, 50.0 * factor) for d in DAYS[:21]])
                for value in self.conn.adj_closes("SPLT"):
                    self.assertAlmostEqual(value, 50.0 * factor, places=6)

    def test_second_run_does_not_rescale_again(self):
        self.conn.add_bars("SPLT", DAYS[:20], [1000.0] * 20, [1000.0] * 20)
        bars = [bar(d, 100.0) for d in DAYS[:25]]
        self.ingest(DAYS[19], bars[:22])
        self.ingest(DAYS[21], bars)
        self.assertEqual(self.conn.adj_closes("SPLT"), [100.0] * 25)

    def test_partial_last_bar_is_not_mistaken_for_an_adjustment(self):
        # The cron runs hourly, so the newest stored bar can be an intraday price.
        self.conn.add_bars("SPLT", DAYS[:20], [100.0] * 20, [100.0] * 19 + [93.0])
        self.ingest(DAYS[19], [bar(d, 100.0) for d in DAYS[:21]])
        self.assertEqual(self.conn.adj_closes("SPLT"), [100.0] * 21)

    def test_no_overlap_fails_the_ticker_without_writing(self):
        self.conn.add_bars("SPLT", DAYS[:20], [1000.0] * 20, [1000.0] * 20)
        summary = self.ingest(DAYS[19], [bar(d, 100.0) for d in DAYS[20:22]])
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(self.conn.adj_closes("SPLT"), [1000.0] * 20)

    def test_rescale_rolls_back_if_the_new_bars_cannot_be_written(self):
        self.conn.add_bars("SPLT", DAYS[:20], [1000.0] * 20, [1000.0] * 20)
        bars = [bar(d, 100.0) for d in DAYS[:21]]
        bars[-1].close = object()  # unbindable, so the upsert raises
        with self.assertRaises(Exception):
            self.ingest(DAYS[19], bars)
        self.assertEqual(self.conn.adj_closes("SPLT"), [1000.0] * 20)

    def test_new_ticker_still_gets_a_full_backfill(self):
        self.ingest(None, [])
        expected = date.today() - timedelta(days=365 * price_ingestion.DEFAULT_BACKFILL_YEARS)
        self.assertEqual(self.requested_start, expected)


if __name__ == "__main__":
    unittest.main()
