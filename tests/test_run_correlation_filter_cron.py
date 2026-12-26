import importlib.util
import sys
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "run_correlation_filter_cron", "scripts/run_correlation_filter_cron.py"
)
run_correlation_filter_cron = importlib.util.module_from_spec(spec)
sys.modules["run_correlation_filter_cron"] = run_correlation_filter_cron
spec.loader.exec_module(run_correlation_filter_cron)

SCORE_DATE = date(2026, 7, 15)
FULL_HISTORY = 61  # prices, giving the 60 returns Stage 4 looks at


def independent_prices(tickers, seed=0):
    """{ticker: 61 prices} from unrelated random walks."""
    rng = np.random.default_rng(seed)
    return {t: 100 * np.cumprod(1 + rng.normal(0, 0.02, FULL_HISTORY)) for t in tickers}


def near_duplicate(prices, seed=1):
    """Prices that track another series closely (r is about 0.99)."""
    return prices * (1 + np.random.default_rng(seed).normal(0, 0.001, len(prices)))


def run_filter(candidates, prices, held=()):
    """Runs the real main() with only the database faked. `prices` maps each
    ticker to its most recent prices; a short array is a new listing.
    Returns ({ticker: excluded_due_to or None}, job notes)."""
    days = [d.date() for d in pd.bdate_range(end=SCORE_DATE, periods=FULL_HISTORY)]
    price_rows = [
        (ticker, day, close)
        for ticker, series in prices.items()
        for day, close in zip(days[-len(series):], series)
    ]
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = price_rows  # the price query is the only one not patched below
    job_run = MagicMock()
    job = job_run.return_value.__enter__.return_value
    job_run.return_value.__exit__.return_value = False

    module = run_correlation_filter_cron
    with patch.object(module, "get_connection", return_value=conn), \
         patch.object(module, "JobRun", job_run), \
         patch.object(module, "_fetch_stage3_shortlist", return_value=[(t, 0.5) for t in candidates]), \
         patch.object(module, "_fetch_held_long_positions", return_value=[(t, 1000) for t in held]), \
         patch.object(module, "_fetch_sectors", return_value={}), \
         patch.object(sys, "argv", ["prog", "--score-date", SCORE_DATE.isoformat()]):
        module.main()

    written = [
        call.args[1] for call in cur.execute.call_args_list
        if "INSERT INTO correlation_filtered_shortlist" in call.args[0]
    ]
    notes = [call.args[0] for call in job.note.call_args_list]
    return {row[0]: row[4] for row in written}, notes


class TestShortHistoryOnTheOtherSideOfAPair(unittest.TestCase):
    OTHERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]

    def setUp(self):
        self.prices = independent_prices(self.OTHERS)
        self.prices["NEWCO"] = np.array([50.0, 51.0, 50.5])  # 3 days listed, so 2 returns

    def test_new_listing_ranked_first_does_not_block_the_rest(self):
        excluded, _ = run_filter(["NEWCO"] + self.OTHERS, self.prices)
        self.assertEqual(excluded, dict.fromkeys(["NEWCO"] + self.OTHERS))

    def test_new_listing_already_held_does_not_block_candidates(self):
        excluded, _ = run_filter(self.OTHERS, self.prices, held=["NEWCO"])
        self.assertEqual(excluded, dict.fromkeys(self.OTHERS))

    def test_skipped_comparison_is_logged(self):
        _, notes = run_filter(self.OTHERS, self.prices, held=["NEWCO"])
        self.assertTrue(any("NEWCO" in n and "5 candidate(s)" in n for n in notes), notes)

    def test_holding_without_any_prices_is_logged(self):
        excluded, notes = run_filter(self.OTHERS, self.prices, held=["NOPRICES"])
        self.assertEqual(excluded, dict.fromkeys(self.OTHERS))
        self.assertTrue(any("NOPRICES" in n for n in notes), notes)


class TestNearDuplicatesAreStillExcluded(unittest.TestCase):
    def setUp(self):
        self.prices = independent_prices(["AAA", "BBB"])
        self.twin = near_duplicate(self.prices["AAA"])

    def test_lower_ranked_twin_is_dropped(self):
        excluded, notes = run_filter(["AAA", "TWIN", "BBB"], {**self.prices, "TWIN": self.twin})
        self.assertIsNone(excluded["AAA"])
        self.assertIn("correlation (AAA", excluded["TWIN"])
        self.assertIsNone(excluded["BBB"])
        self.assertEqual(notes, ["2/3 candidates passed the filter"])

    def test_holding_is_compared_from_exactly_30_prices(self):
        for days, is_compared in ((29, False), (30, True)):
            with self.subTest(days=days):
                excluded, _ = run_filter(["AAA"], {**self.prices, "TWIN": self.twin[-days:]}, held=["TWIN"])
                self.assertEqual(excluded["AAA"] is not None, is_compared)


if __name__ == "__main__":
    unittest.main()
