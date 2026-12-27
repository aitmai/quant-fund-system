"""
Runs migration 007 and the SQL that depends on it on a real Postgres.
Skipped unless TEST_DATABASE_URL is set. Point it at a throwaway database:
everything happens in a temporary schema that is dropped afterwards.
"""

import glob
import os
import unittest
import uuid
from contextlib import redirect_stderr
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import psycopg2

from src.ingestion import fundamentals_ingestion, price_ingestion
from src.ingestion.price_ingestion import backfill_start, upsert_price_bars, upsert_splits
from scripts.backfill_spy_price_history import backfill_spy_prices, ensure_spy_in_universe
from scripts.run_correlation_filter_cron import _fetch_returns_matrix
from scripts.run_risk_sizing_cron import _fetch_realized_vol
from src.providers.price_provider_base import PriceBar
from src.providers.sec_edgar_provider import SECEdgarProvider, _fetch_price_index


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "TEST_DATABASE_URL is not set")
class TestSplitStorage(unittest.TestCase):
    def setUp(self):
        self.conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
        self.addCleanup(self.conn.close)
        schema = f"test_{uuid.uuid4().hex[:8]}"
        self._run(f"CREATE SCHEMA {schema}; SET search_path TO {schema}")
        self.addCleanup(self._run, f"DROP SCHEMA {schema} CASCADE")
        for path in sorted(glob.glob("migrations/00[1-5]_*.sql")):
            self._run(Path(path).read_text())
        self.migration = Path("migrations/007_as_traded_prices_and_splits.sql").read_text()
        self._run("INSERT INTO universe (ticker) VALUES ('TEST')")

    def _run(self, sql):
        with self.conn, self.conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall() if cur.description else None

    def _bar(self, day, close, split_ratio=None):
        return PriceBar("TEST", day, close, close, close, close, close, 100, split_ratio)

    def test_migration_keeps_old_rows_but_does_not_trust_them(self):
        self._run("INSERT INTO price_history (ticker, date, close) VALUES ('TEST', '2024-01-02', 40.5)")
        self._run(self.migration)
        self._run(self.migration)  # safe to run twice
        self.assertEqual(self._run("SELECT close::float, close_as_traded FROM price_history"), [(40.5, None)])
        self.assertEqual(_fetch_price_index(self.conn, "TEST"), (["2024-01-02"], [None], []))

        upsert_price_bars(self.conn, [self._bar(date(2024, 1, 2), 405.0)])
        self.assertEqual(_fetch_price_index(self.conn, "TEST"), (["2024-01-02"], [405.0], []))

    def test_a_split_is_stored_once(self):
        self._run(self.migration)
        monday = date(2024, 6, 10)
        for day in (monday, monday, date(2024, 6, 11)):  # seen again, and dated a day later by the other provider
            upsert_splits(self.conn, [self._bar(day, 120.0, split_ratio=10.0)])
        upsert_splits(self.conn, [self._bar(date(2025, 6, 10), 120.0, split_ratio=10.0)])  # a different split
        self.assertEqual(
            _fetch_price_index(self.conn, "TEST")[2], [("2024-06-10", 10.0), ("2025-06-10", 10.0)])

    def test_a_new_download_starts_at_the_oldest_stored_row(self):
        self._run(self.migration)
        today = date(2026, 12, 28)
        default = backfill_start(self.conn, "TEST", today)
        self.assertEqual(default, today - timedelta(days=365 * price_ingestion.DEFAULT_BACKFILL_YEARS))
        self._run("INSERT INTO price_history (ticker, date, close) VALUES ('TEST', '2026-01-02', 1)")
        self.assertEqual(backfill_start(self.conn, "TEST", today), default)
        self._run("INSERT INTO price_history (ticker, date, close) VALUES ('TEST', '2019-01-02', 1)")
        self.assertEqual(backfill_start(self.conn, "TEST", today), date(2019, 1, 2))

    def test_a_ticker_without_a_fetch_date_is_downloaded_from_its_oldest_row(self):
        self._run(self.migration)
        self._run("INSERT INTO price_history (ticker, date, close) VALUES ('TEST', '2019-01-02', 1)")
        bars = [self._bar(date(2019, 1, 2), 4.0), self._bar(date(2019, 1, 3), 4.0)]
        with patch.object(price_ingestion, "fetch_with_fallback", return_value=(bars, "tiingo")) as fetch, \
                patch.object(price_ingestion, "REQUEST_DELAY_SECONDS", 0):
            price_ingestion.run(self.conn)
        self.assertLessEqual(fetch.call_args.args[2], date(2019, 1, 2))
        # One row replaced and one added, both now known to be as traded.
        self.assertEqual(
            self._run("SELECT date, close::float, close_as_traded FROM price_history ORDER BY date"),
            [(date(2019, 1, 2), 4.0, True), (date(2019, 1, 3), 4.0, True)])

    def test_spy_backfill_marks_its_rows(self):
        self._run(self.migration)
        bar = PriceBar("SPY", date(2024, 1, 2), 1, 1, 1, 1, 1, 100)
        ensure_spy_in_universe(self.conn)
        with patch("scripts.backfill_spy_price_history.YFinanceProvider") as provider:
            provider.return_value.fetch_history.return_value = [bar]
            backfill_spy_prices(self.conn, 1)
        self.assertEqual(self._run("SELECT close_as_traded FROM price_history"), [(True,)])

    def test_a_split_is_not_a_loss_to_the_risk_scripts(self):
        self._run(self.migration)
        first = date(2024, 6, 3)
        for i in range(30):  # steady price, 10-for-1 split halfway
            close = 1000 if i < 15 else 100
            upsert_price_bars(self.conn, [PriceBar(
                "TEST", first + timedelta(days=i), close, close, close, close, 100 + i % 2, 1)])
        last = first + timedelta(days=29)
        with self.conn, self.conn.cursor() as cur:
            volatility = _fetch_realized_vol(cur, "TEST", last)
            returns = _fetch_returns_matrix(cur, ["TEST"], last, 20)
        self.assertLess(float(volatility), 0.5)
        self.assertLess(float(abs(returns["TEST"]).max()), 0.05)

    def test_waiting_keeps_the_ticker_in_the_queue_and_forgives_earlier_failures(self):
        for module, data_type in ((price_ingestion, "price"), (fundamentals_ingestion, "fundamentals")):
            with self.subTest(data_type):
                module.seed_new_tickers(self.conn)
                self._run(f"UPDATE ingestion_state SET fetch_status = 'failed', retry_count = 3, "
                          f"last_attempt_at = NOW() WHERE data_type = '{data_type}'")
                self.assertEqual(module.get_candidates(self.conn, 5), [])
                module.mark_waiting(self.conn, "TEST")
                self.assertEqual([c[0] for c in module.get_candidates(self.conn, 5)], ["TEST"])
                self._run("INSERT INTO universe (ticker) VALUES ('NEXT') ON CONFLICT DO NOTHING")
                module.seed_new_tickers(self.conn)
                self._run("UPDATE ingestion_state SET last_attempt_at = NOW() - "
                          "CASE ticker WHEN 'NEXT' THEN INTERVAL '2 hours' ELSE INTERVAL '1 hour' END")
                module.mark_waiting(self.conn, "NEXT")  # to the back of the queue
                self.assertEqual([c[0] for c in module.get_candidates(self.conn, 5)], ["TEST", "NEXT"])

    def test_upgrade_never_replaces_a_good_ratio_with_null(self):
        """Fundamentals run in every order around the migration and the new
        price download. 1,000 shares at $404, $100 of free cash flow."""
        self._run("INSERT INTO price_history (ticker, date, close) VALUES ('TEST', '2024-03-06', 101)")
        self._run("INSERT INTO fundamentals (ticker, report_date, filed_date, fcf_yield) "
                  "VALUES ('TEST', '2024-03-06', '2024-03-06', 0.5)")
        self._run("UPDATE universe SET cik = '1'")

        def flow(value):
            return {"units": {"USD": [
                {"start": "2023-03-08", "end": "2024-03-06", "val": value, "filed": "2024-03-20"}]}}

        shares = {"units": {"shares": [{"end": "2024-03-06", "val": 4000, "filed": "2024-03-20"}]}}
        facts = {"facts": {
            "us-gaap": {"NetIncomeLoss": flow(50), "NetCashProvidedByUsedInOperatingActivities": flow(100)},
            "dei": {"EntityCommonStockSharesOutstanding": shares}}}

        def ingest_and_read():
            self._run("DELETE FROM ingestion_state")
            with patch.object(SECEdgarProvider, "_fetch_company_facts", return_value=facts), \
                    patch.dict(os.environ, {"SEC_EDGAR_USER_AGENT": "test"}), \
                    patch.object(fundamentals_ingestion, "REQUEST_DELAY_SECONDS", 0), redirect_stderr(StringIO()):
                fundamentals_ingestion.run(self.conn)
            return self._run("SELECT fcf_yield::float FROM fundamentals")[0][0]

        self.assertEqual(ingest_and_read(), 0.5)  # before the migration
        self._run(self.migration)
        self.assertEqual(ingest_and_read(), 0.5)  # before the prices are downloaded again
        bars = [self._bar(date(2024, 3, 6), 404.0), self._bar(date(2024, 3, 7), 102.0, split_ratio=4.0)]
        upsert_splits(self.conn, bars)
        upsert_price_bars(self.conn, bars)
        self.assertAlmostEqual(ingest_and_read(), 100 / 404_000)


if __name__ == "__main__":
    unittest.main()
