"""What the ingestion cron logs and exits with when it did no useful work."""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import scripts.run_ingestion_cron as cron
from src.ingestion import fundamentals_ingestion, price_ingestion
from src.providers.price_provider_base import PriceProviderError


class TestIngestionOutcome(unittest.TestCase):
    def setUp(self):
        self.cursor = MagicMock()
        self.conn = MagicMock()
        self.conn.cursor.return_value.__enter__.return_value = self.cursor

    def _run(self, only, *patches):
        for p in patches:
            p.start()
        try:
            with patch.object(cron, "get_connection", return_value=self.conn), \
                 patch.object(sys, "argv", ["run_ingestion_cron.py", "--only", only]):
                exit_code = cron.main()
        finally:
            for p in patches:
                p.stop()
        update = [c for c in self.cursor.execute.call_args_list if "UPDATE job_runs" in c[0][0]][0]
        return exit_code, update[0][1][1]

    def _fundamentals(self, remaining=(10, "")):
        return [
            patch.object(fundamentals_ingestion, "seed_new_tickers"),
            patch.object(fundamentals_ingestion.budget, "remaining_ticker_budget", return_value=remaining),
        ]

    def _prices(self, tickers, fetch):
        return [
            patch.object(price_ingestion, "seed_new_tickers"),
            patch.object(price_ingestion.budget, "remaining_ticker_budget", return_value=(10, "")),
            patch.object(price_ingestion.budget, "record_usage"),
            patch.object(price_ingestion, "get_candidates", return_value=[(t, None, 0) for t in tickers]),
            patch.object(price_ingestion, "fetch_with_fallback", side_effect=fetch),
            patch.object(price_ingestion, "upsert_price_bars"),
            patch.object(price_ingestion, "REQUEST_DELAY_SECONDS", 0),
        ]

    def test_missing_sec_user_agent_is_skipped_and_fails_the_run(self):
        env = {k: v for k, v in os.environ.items() if k != "SEC_EDGAR_USER_AGENT"}
        result = self._run("fundamentals", *self._fundamentals(), patch.dict(os.environ, env, clear=True))
        self.assertEqual(result, (1, "skipped"))

    def test_budget_used_up_is_normal(self):
        result = self._run("fundamentals", *self._fundamentals(remaining=(0, "daily budget used")))
        self.assertEqual(result, (0, "complete"))

    def test_every_price_fetch_failing_fails_the_run(self):
        result = self._run("price", *self._prices(["AAA", "BBB"], PriceProviderError("down", retryable=True)))
        self.assertEqual(result, (1, "degraded"))

    def test_stopping_early_after_some_success_is_degraded_but_exits_zero(self):
        fetch = [([], "yfinance")] + [PriceProviderError("throttled", retryable=True)] * 2
        with patch.object(price_ingestion, "MAX_CONSECUTIVE_FAILURES", 2):
            result = self._run("price", *self._prices(["AAA", "BBB", "CCC"], fetch))
        self.assertEqual(result, (0, "degraded"))

    def test_one_bad_ticker_does_not_change_the_status(self):
        fetch = [([], "yfinance"), PriceProviderError("delisted", retryable=False)]
        result = self._run("price", *self._prices(["AAA", "BBB"], fetch))
        self.assertEqual(result, (0, "complete"))

    def test_nothing_due_is_normal(self):
        self.assertEqual(self._run("price", *self._prices([], None)), (0, "complete"))


if __name__ == "__main__":
    unittest.main()
