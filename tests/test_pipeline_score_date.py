"""
Stages 2-5 must agree on which session they are working on, however late
the scheduled job starts. Each test runs a real entrypoint with the clock
stopped at Friday 00:30 UTC, which is still Thursday evening in New York.
"""

import importlib.util
import sys
import unittest
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, ".")

FRIDAY_0030_UTC = datetime(2026, 7, 17, 0, 30, tzinfo=timezone.utc)
THURSDAY = date(2026, 7, 16)
FRIDAY = date(2026, 7, 17)


class StoppedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return FRIDAY_0030_UTC.astimezone(tz)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPipelineScoreDate(unittest.TestCase):
    def run_script(self, name, *args, **replacements):
        """Run a script's main() against a fake database; returns the cursor."""
        script = load_script(name)
        conn = MagicMock()
        with (
            patch("src.trading_session.datetime", StoppedDatetime),
            patch.object(sys, "argv", [name, *args]),
            patch.multiple(script, get_connection=lambda: conn, **replacements),
        ):
            try:
                script.main()
            except SystemExit:
                pass  # Stages 3-5 exit when the stage before them left no rows.
        return conn.cursor.return_value.__enter__.return_value

    def test_stage_2_scores_the_completed_session(self):
        scoring = MagicMock()
        self.run_script("run_factor_scoring_cron", run_factor_scoring=scoring)
        self.assertEqual(scoring.run.call_args.kwargs["score_date"], THURSDAY)

    def test_stage_3_ranks_the_completed_session(self):
        features = MagicMock(return_value=pd.DataFrame())
        self.run_script(
            "run_ml_ranking_cron",
            _load_latest_model=lambda cur: ("model-1", MagicMock()),
            fetch_monthly_features=features,
        )
        self.assertEqual(features.call_args.args[1], THURSDAY)

    def test_stage_4_filters_the_completed_session(self):
        shortlist = MagicMock(return_value=[])
        self.run_script("run_correlation_filter_cron", _fetch_stage3_shortlist=shortlist)
        self.assertEqual(shortlist.call_args.args[1], THURSDAY)

    def picks_written(self, *args):
        accepted = MagicMock(return_value=[("AAPL", 1)])
        cursor = self.run_script(
            "run_risk_sizing_cron", *args,
            _fetch_stage4_accepted=accepted,
            _fetch_realized_vol=lambda cur, ticker, as_of: 0.30,
        )
        trade_dates = [
            call.args[1][1] for call in cursor.execute.call_args_list
            if "INSERT INTO daily_picks" in call.args[0]
        ]
        return accepted.call_args.args[1], trade_dates

    def test_stage_5_picks_are_for_the_very_next_session(self):
        # Dating this run Friday would skip Friday and write picks for Monday.
        self.assertEqual(self.picks_written(), (THURSDAY, [FRIDAY]))

    def test_explicit_score_date_still_wins(self):
        self.assertEqual(
            self.picks_written("--score-date", "2026-07-08"),
            (date(2026, 7, 8), [date(2026, 7, 9)]),
        )


if __name__ == "__main__":
    unittest.main()
