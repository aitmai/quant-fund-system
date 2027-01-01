"""Daily job, exchange clock and CLI safeguards without external services."""
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from scripts import run_ml_ranking_cron as cli
from src.backtest import InputError
from src.scoring import ml_ranking as ranking
from src.scoring.market import closed_session, load_market
from src.scoring.point_in_time import rank_history, sessions

DAY = date(2024, 12, 31)


class TestRanking(unittest.TestCase):
    def setUp(self):
        self.conn = MagicMock()
        self.cur = self.conn.cursor.return_value.__enter__.return_value

    def score(self):
        return ranking.run(self.conn, DAY, run_type="manual", triggered_by="gui")

    def test_holiday_weekend_preclose_and_early_close(self):
        for moment, expected in [
            ("2024-12-24 17:59Z", "2024-12-23"), ("2024-12-24 18:00Z", "2024-12-24"),
            ("2024-12-25 23:50Z", "2024-12-24"), ("2024-12-28 21:10Z", "2024-12-27"),
            ("2024-07-12 20:00Z", "2024-07-12"), ("2024-07-12 19:59Z", "2024-07-11"),
        ]:
            self.assertEqual(closed_session(now=pd.Timestamp(moment)).isoformat(), expected)
        for d in ["2024-12-24", "2024-12-25", "2024-12-26", "0001-01-01"]:
            with self.assertRaises(InputError):
                closed_session(date.fromisoformat(d), now=pd.Timestamp("2024-12-24 17:59Z"))
        with self.assertRaisesRegex(InputError, "valid exchange"):
            closed_session(date(2024, 12, 25), now=pd.Timestamp("2024-12-27 00:00Z"))

    def test_missing_market_and_empty_scores_never_replace_previous_rankings(self):
        for mocker in [patch.object(ranking, "load_market", side_effect=InputError("no data")),
                       patch.object(ranking, "rank_history", return_value=pd.DataFrame({"pick_rank": []}))]:
            with patch.object(ranking, "load_market"), mocker, self.assertRaises(ranking.RankingUnavailable):
                self.score()
        self.cur.executemany.assert_not_called()
        self.assertFalse(any("DELETE" in call.args[0] for call in self.cur.execute.call_args_list))

    def test_invalid_probabilities_cannot_be_published(self):
        cal = sessions(date(2022, 1, 3), DAY)
        rng = np.random.default_rng(10)
        bars = pd.concat([pd.DataFrame(dict(ticker=sym, sector="Tech", day=cal,
                                            adjusted=100 + rng.normal(size=len(cal))))
                          for sym in ["AAA", "BBB", "CCC"]])
        with patch("sklearn.pipeline.Pipeline.predict_proba", return_value=np.array([[0, np.nan]])), \
                self.assertRaisesRegex(InputError, "Invalid model probability"):
            rank_history(bars, pd.DataFrame(), cal, cal[-1])

    def test_market_rejects_bad_prices_missing_session_and_future_dates(self):
        base = dict(ticker="AAA", sector="Tech", day=DAY, open=10, close=11,
                    low=9, high=12, adjusted=11, volume=10)
        for rows in [[], [base, base], [dict(base, day=date(2024, 12, 29))],
                     [dict(base, high=8)], [dict(base, volume=-1)], [dict(base, low=11)],
                     [dict(base, adjusted=float("inf"))], [dict(base, close=0)],
                     [dict(base, volume=0)], [dict(base, close=None)], [dict(base, open=Decimal("NaN"))]]:
            self.cur.fetchall.side_effect = [[base], rows]
            with self.subTest(rows=rows), self.assertRaises(InputError):
                load_market(self.cur, DAY, DAY)
        for day in (date.max, date(2024, 12, 28)):
            with self.assertRaises(InputError):
                load_market(self.cur, day, day)
        self.cur.fetchall.side_effect = [[base], [base]]
        with self.assertRaisesRegex(InputError, "earlier session"):
            load_market(self.cur, DAY, DAY, backtest=True)

    def test_exclusion_reasons_distinguish_missing_bars_peers_and_history(self):
        days = sessions(date(2024, 6, 3), DAY)
        sectors = {s: "Tech" for s in ["OK", "NONE", "NEW", "LONG", "GAP"]}
        sectors["SOLO"] = "Energy"
        bars = pd.concat([pd.DataFrame({"ticker": ticker, "day": index, "adjusted": 100})
                          for ticker, index in [("OK", days), ("LONG", days), ("NEW", days[-3:]),
                                                ("SOLO", days), ("GAP", days[:-1])]])
        market = SimpleNamespace(calendar=days, bars=bars, sectors=sectors)
        self.assertEqual(ranking.exclusions(market, pd.DataFrame({"ticker": ["OK"]})), {
            "NONE": "Missing close", "GAP": "Missing close", "SOLO": "No sector peers",
            "LONG": "No eligible factor", "NEW": "Short price history and no usable fundamentals",
        })

    def test_cli_runs_same_inference_with_cron_audit(self):
        result = ranking.RankingResult("model1", DAY.replace(day=1), [("AAA", .42)], DAY, date(2024, 11, 1))
        output = io.StringIO()
        with patch.object(cli, "get_connection", return_value=self.conn), redirect_stdout(output), \
                patch.object(cli, "run", return_value=result) as run, \
                patch("sys.argv", ["rank", "--score-date", DAY.isoformat(), "--triggered-by", "local"]):
            self.assertEqual(cli.main(), 0)
        self.assertIn("Scored 1 tickers", output.getvalue())
        run.assert_called_once_with(self.conn, DAY, run_type="cron", triggered_by="local")
        self.conn.close.assert_called_once()

    def test_cli_reports_bad_session(self):
        with patch.object(cli, "get_connection", return_value=self.conn), redirect_stderr(io.StringIO()), \
                patch("sys.argv", ["rank", "--score-date", "2024-12-25"]):
            self.assertEqual(cli.main(), 1)
        self.conn.close.assert_called_once()
