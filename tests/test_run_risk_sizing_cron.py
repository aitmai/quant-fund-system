import importlib.util
import sys
import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "run_risk_sizing_cron", "scripts/run_risk_sizing_cron.py"
)
run_risk_sizing_cron = importlib.util.module_from_spec(spec)
sys.modules["run_risk_sizing_cron"] = run_risk_sizing_cron
spec.loader.exec_module(run_risk_sizing_cron)

from src.hedge.volatility import (
    blended_volatility_annualized,
    daily_returns_pct,
    realized_volatility_annualized,
)

SCORE_DATE = date(2026, 7, 15)


def _prices(days, seed=0):
    returns = np.random.RandomState(seed).normal(0, 0.02, days)
    return [Decimal(str(round(p, 4))) for p in 100 * np.cumprod(1 + returns)]


def _returns_pct(prices):
    return daily_returns_pct(pd.Series([float(p) for p in prices]))


def _price_cursor(prices):
    """Cursor over a price history given oldest-first, honoring the query's LIMIT."""
    cur = MagicMock()
    newest_first = [(p,) for p in reversed(prices)]
    cur.fetchall.side_effect = lambda: newest_first[: cur.execute.call_args[0][1][2]]
    return cur


class TestFetchRealizedVol(unittest.TestCase):
    def test_blends_both_windows_given_a_full_year(self):
        prices = _prices(400)
        job = MagicMock()
        vol = run_risk_sizing_cron._fetch_realized_vol(_price_cursor(prices), job, "AAA", SCORE_DATE)
        self.assertAlmostEqual(vol, blended_volatility_annualized(_returns_pct(prices)))
        job.note.assert_not_called()

    def test_short_history_uses_21_day_vol_and_is_logged(self):
        prices = _prices(100)
        job = MagicMock()
        vol = run_risk_sizing_cron._fetch_realized_vol(_price_cursor(prices), job, "AAA", SCORE_DATE)
        self.assertAlmostEqual(vol, realized_volatility_annualized(_returns_pct(prices), window=21))
        job.note.assert_called_once()
        self.assertIn("AAA", job.note.call_args[0][0])

    def test_too_little_history_returns_none(self):
        job = MagicMock()
        for days in (10, 21):  # 21 prices give only 20 returns
            self.assertIsNone(
                run_risk_sizing_cron._fetch_realized_vol(_price_cursor(_prices(days)), job, "AAA", SCORE_DATE)
            )
        job.note.assert_not_called()

    def test_long_window_of_21_restores_21_day_vol(self):
        prices = _prices(400)
        with patch.object(run_risk_sizing_cron, "LONG_VOL_WINDOW_DAYS", 21):
            vol = run_risk_sizing_cron._fetch_realized_vol(_price_cursor(prices), MagicMock(), "AAA", SCORE_DATE)
        self.assertAlmostEqual(vol, realized_volatility_annualized(_returns_pct(prices), window=21))

    def test_reads_split_adjusted_prices_up_to_the_score_date_only(self):
        cur = _price_cursor(_prices(400))
        run_risk_sizing_cron._fetch_realized_vol(cur, MagicMock(), "AAA", SCORE_DATE)
        sql, params = cur.execute.call_args[0]
        self.assertIn("COALESCE(adj_close, close)", sql)
        self.assertIn("date <= %s", sql)
        self.assertEqual(params[:2], ("AAA", SCORE_DATE))


class TestMain(unittest.TestCase):
    @patch("run_risk_sizing_cron._fetch_realized_vol")
    @patch("run_risk_sizing_cron._fetch_stage4_accepted")
    @patch("run_risk_sizing_cron.JobRun")
    @patch("run_risk_sizing_cron.get_connection")
    def test_writes_inverse_vol_sizes_and_skips_unsizeable(self, mock_conn, _job_run, mock_accepted, mock_vol):
        mock_accepted.return_value = [("AAA", 1), ("NEW", 2), ("BBB", 3)]
        mock_vol.side_effect = lambda cur, job, ticker, as_of: {"AAA": 0.30, "NEW": None, "BBB": 0.15}[ticker]
        with patch.object(sys, "argv", ["run_risk_sizing_cron.py", "--score-date", "2026-07-15"]):
            run_risk_sizing_cron.main()

        cur = mock_conn.return_value.cursor.return_value.__enter__.return_value
        inserts = [c[0][1] for c in cur.execute.call_args_list if "INSERT INTO daily_picks" in c[0][0]]
        sizes = {params[0]: params[2] for params in inserts}
        self.assertEqual(set(sizes), {"AAA", "BBB"})
        self.assertAlmostEqual(sizes["AAA"], 500.0)
        self.assertAlmostEqual(sizes["BBB"], 1000.0)


if __name__ == "__main__":
    unittest.main()
