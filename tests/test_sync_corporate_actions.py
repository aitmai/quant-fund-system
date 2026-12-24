"""
The run() tests need nothing. The end-to-end tests run the real scripts and
SQL on Postgres and are skipped unless TEST_DATABASE_URL is set:

    TEST_DATABASE_URL=postgresql://localhost/postgres python -m pytest tests/test_sync_corporate_actions.py

They work inside a temporary schema that is dropped afterwards.
"""

import glob
import os
import sys
import unittest
import uuid
from datetime import date
from unittest.mock import MagicMock, patch

import psycopg2

from scripts import compute_portfolio_snapshot, record_trade, sync_corporate_actions
from src.portfolio.corporate_actions import Dividend, Split, Trade
from src.providers.corporate_actions_provider import ReportedActions
from src.providers.price_provider_base import PriceProviderError

FETCH = "scripts.sync_corporate_actions.fetch_reported_actions"
NOTHING = ReportedActions([], [])


@patch("scripts.sync_corporate_actions.REQUEST_DELAY_SECONDS", 0)
@patch("scripts.sync_corporate_actions.sync_ticker", return_value=([], []))
@patch("scripts.sync_corporate_actions.ledger.fetch_trades")
class TestRun(unittest.TestCase):
    def _trades(self, *tickers):
        return {t: [Trade(date(2024, 1, 2), "buy", 1, 100)] for t in tickers}

    def test_one_failed_ticker_is_reported_and_the_rest_still_run(self, fetch_trades, sync_ticker):
        fetch_trades.return_value = self._trades("AAA", "BBB", "CCC")
        with patch(FETCH, side_effect=[NOTHING, PriceProviderError("throttled"), NOTHING]):
            problems = sync_corporate_actions.run(MagicMock(), MagicMock(), date(2024, 6, 1))
        self.assertEqual(sync_ticker.call_count, 2)
        self.assertEqual(len(problems), 1)
        self.assertIn("BBB: not checked", problems[0])

    def test_stops_early_when_everything_fails(self, fetch_trades, sync_ticker):
        fetch_trades.return_value = self._trades(*[f"T{i:02d}" for i in range(40)])
        with patch(FETCH, side_effect=PriceProviderError("throttled")) as fetch:
            problems = sync_corporate_actions.run(MagicMock(), MagicMock(), date(2024, 6, 1))
        self.assertEqual(fetch.call_count, sync_corporate_actions.MAX_CONSECUTIVE_FAILURES)
        self.assertIn("stopped after", problems[-1])


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "TEST_DATABASE_URL is not set")
class TestEndToEnd(unittest.TestCase):
    BOUGHT, SPLIT_DAY = date(2024, 3, 1), date(2024, 6, 10)

    def setUp(self):
        self.schema = f"test_{uuid.uuid4().hex[:8]}"
        self.db = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
        self.db.autocommit = True
        self.cur = self.db.cursor()
        self.cur.execute(f"CREATE SCHEMA {self.schema}; SET search_path TO {self.schema}")
        self.addCleanup(self.db.close)
        self.addCleanup(self.cur.execute, f"DROP SCHEMA {self.schema} CASCADE")
        for path in sorted(glob.glob("migrations/*.sql")):
            with open(path) as f:
                self.cur.execute(f.read())
        self.cur.execute("INSERT INTO fund_metadata (id, fund_start_date, initial_capital) VALUES (1, %s, 10000)",
                         (self.BOUGHT,))
        self.cur.execute("INSERT INTO universe (ticker) VALUES ('NVDA')")

    def _connect(self):
        return psycopg2.connect(os.environ["TEST_DATABASE_URL"], options=f"-c search_path={self.schema}")

    def _main(self, module, *args):
        with patch.object(module, "get_connection", self._connect), patch.object(sys, "argv", ["x", *args]):
            module.main()

    def _trade(self, side, quantity, price, day):
        self._main(record_trade, "--ticker", "NVDA", "--side", side, "--sleeve", "long", "--instrument-type",
                   "equity", "--quantity", str(quantity), "--price", str(price), "--trade-date", str(day))

    def _sync(self, splits=(), dividends=()):
        with patch(FETCH, return_value=ReportedActions(list(splits), list(dividends))):
            self._main(sync_corporate_actions)

    def _nav(self, day):
        self._main(compute_portfolio_snapshot, "--date", str(day))
        return float(self._one("SELECT total_nav FROM portfolio_snapshots WHERE snapshot_date = %s", day))

    def _price(self, day, close):
        self.cur.execute("INSERT INTO price_history (ticker, date, close) VALUES ('NVDA', %s, %s)", (day, close))

    def _one(self, sql, *params):
        self.cur.execute(sql, params)
        row = self.cur.fetchone()
        return row[0] if row else None

    def test_split_and_dividends_reach_nav(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        self._price(date(2024, 6, 7), 1200)
        split = Split(self.SPLIT_DAY, 10.0)
        dividends = [Dividend(date(2024, 3, 5), 2.0), Dividend(date(2024, 6, 11), 0.5)]
        self._sync([split], dividends)
        self._sync([split], dividends)  # a second run must change nothing

        self.assertEqual(self._one("SELECT quantity FROM positions"), 50)
        self.assertEqual(self._one("SELECT avg_cost_basis FROM positions"), 100)
        # Split day, new close not in yet: 5,000 cash + 5 x 1,200 + 5 x $2.
        self.assertAlmostEqual(self._nav(self.SPLIT_DAY), 11010)
        self._price(date(2024, 6, 11), 121)
        # 5,000 cash + 50 x 121 + 5 x $2 + 50 x $0.50.
        self.assertAlmostEqual(self._nav(date(2024, 6, 11)), 11085)

        self._trade("sell", 50, 121, date(2024, 6, 12))
        self.assertAlmostEqual(float(self._one("SELECT realized_gain_loss FROM realized_pnl")), 1050)
        self.assertAlmostEqual(self._nav(date(2024, 6, 12)), 11085)  # dividends stay after the sale

    def test_split_keeps_market_value_until_the_next_snapshot(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        self._sync([Split(self.SPLIT_DAY, 10.0)])
        self.assertEqual(self._one("SELECT market_value FROM positions"), 5000)
        self.assertEqual(self._one("SELECT current_price FROM positions"), 100)

    def test_spinoff_is_flagged_every_run_until_reviewed_and_never_applied(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        for _ in range(2):
            with self.assertRaises(SystemExit) as stop:
                self._sync([Split(date(2024, 4, 2), 1.253)])
            self.assertIn("review by hand", str(stop.exception))
        self.assertEqual(self._one("SELECT quantity FROM positions"), 5)
        self.cur.execute("UPDATE corporate_actions SET resulting_ticker = 'GEV'")
        self._sync([Split(date(2024, 4, 2), 1.253)])

    def test_row_corrected_by_hand_is_not_overwritten(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        self.cur.execute(
            """INSERT INTO corporate_actions (ticker, action_date, action_type, split_ratio, detected_by)
               VALUES ('NVDA', '2024-04-02', 'split', 1.05, 'manual')""")
        self._sync([Split(date(2024, 4, 2), 1.05)])
        self.assertEqual(self._one("SELECT COUNT(*) FROM corporate_actions"), 1)
        self.assertAlmostEqual(float(self._one("SELECT quantity FROM positions")), 5.25)

    def test_sale_typed_in_before_the_sync_is_repaired_and_flagged(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        self._trade("sell", 5, 121, date(2024, 6, 12))  # 5 of the 50 new shares: closes the row
        self.assertIsNone(self._one("SELECT quantity FROM positions"))
        with self.assertRaises(SystemExit) as stop:
            self._sync([Split(self.SPLIT_DAY, 10.0)])
        self.assertIn("check realized_pnl", str(stop.exception))
        self.assertEqual(self._one("SELECT quantity FROM positions"), 45)
        self.assertEqual(self._one("SELECT purchase_date FROM positions"), self.BOUGHT)

    def test_snapshot_warns_until_a_sync_has_completed(self):
        self._trade("buy", 5, 1000, self.BOUGHT)
        note = "SELECT error_message FROM job_runs WHERE stage = 'portfolio_snapshot' ORDER BY start_time DESC LIMIT 1"
        self._nav(date(2024, 6, 7))
        self.assertIn("NAV may be wrong", self._one(note))
        self._sync()
        self._nav(date(2024, 6, 7))
        self.assertNotIn("NAV may be wrong", self._one(note))


if __name__ == "__main__":
    unittest.main()
