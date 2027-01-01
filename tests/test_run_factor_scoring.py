"""Factor publishing uses the same session grid and missing-data rules as ML."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd

from src.scoring import run_factor_scoring as scoring
from src.scoring.market import Market
from src.scoring.point_in_time import sessions

DAY = date(2024, 7, 12)


class TestRunFactorScoring(unittest.TestCase):
    def setUp(self):
        self.conn = MagicMock()
        self.cur = self.conn.cursor.return_value.__enter__.return_value
        self.cur.fetchone.return_value = {"active": True}

    def score(self, tickers, quoted, job=None):
        cal = sessions(date(2023, 1, 3), DAY)
        frames = [pd.DataFrame(dict(day=cal, ticker=ticker, sector="Tech",
                                    adjusted=[100 + i + n for i in range(len(cal))]))
                  for n, ticker in enumerate(quoted)]
        market = Market(pd.concat(frames, ignore_index=True), pd.DataFrame(), cal, len(cal) - 1,
                        dict.fromkeys(tickers, "Tech"), {})
        with patch.object(scoring, "load_market", return_value=market):
            return scoring.run(self.conn, job=job, score_date=DAY)

    def test_no_active_tickers_skips_cleanly(self):
        self.cur.fetchone.return_value = {"active": False}
        summary = scoring.run(self.conn, score_date=DAY)
        self.assertEqual(summary, {"total_active": 0, "scored": 0})
        self.cur.executemany.assert_not_called()

    def test_diagnostic_summary_counts_missing_against_total_active(self):
        summary = self.score(["AAA", "BBB", "CCC", "DDD"], ["AAA", "DDD"])
        self.assertEqual(summary["total_active"], 4)
        self.assertEqual(summary["scored_at_least_one"], 2)
        self.assertEqual(summary["momentum"]["missing"], 2)
        self.assertEqual(summary["lowvol"]["missing"], 2)
        self.assertEqual(summary["quality"]["missing"], 4)
        self.assertEqual(summary["value"]["populated"], 0)

    def test_lone_qualifying_ticker_in_sector_still_excluded(self):
        summary = self.score(["AAA"], ["AAA"])
        self.assertEqual(summary["momentum"]["populated"], 0)
        self.assertEqual(summary["momentum"]["missing"], 1)
        self.assertEqual(summary["momentum"]["insufficient_history"], 0)

    def test_upsert_writes_one_row_per_active_ticker(self):
        self.score(["AAA", "BBB"], ["AAA"])
        self.cur.executemany.assert_called_once()
        rows = self.cur.executemany.call_args.args[1]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][:6], ("BBB", DAY, None, None, None, None))

    def test_job_note_called_with_summary_when_job_provided(self):
        job = MagicMock(run_type="manual", run_id="test-run-id")
        self.score(["AAA"], ["AAA"], job=job)
        job.note.assert_called_once()
        self.assertEqual(self.cur.executemany.call_args.args[1][0][-2:], ("manual", "test-run-id"))
