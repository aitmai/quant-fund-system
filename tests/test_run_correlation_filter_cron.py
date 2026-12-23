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
    "run_correlation_filter_cron", "scripts/run_correlation_filter_cron.py"
)
stage4 = importlib.util.module_from_spec(spec)
sys.modules["run_correlation_filter_cron"] = stage4
spec.loader.exec_module(stage4)

SCORE_DATE = date(2026, 12, 22)


class TestFetchTotalNav(unittest.TestCase):
    def _nav_for(self, *rows):
        cur = MagicMock()
        cur.fetchone.side_effect = rows
        return stage4._fetch_total_nav(cur, SCORE_DATE)

    def test_uses_the_latest_snapshot(self):
        self.assertEqual(self._nav_for((Decimal("1050000"),)), 1_050_000.0)

    def test_falls_back_to_initial_capital_before_the_first_snapshot(self):
        self.assertEqual(self._nav_for(None, (Decimal("1000000"),)), 1_000_000.0)

    def test_is_none_when_the_fund_is_not_set_up(self):
        self.assertIsNone(self._nav_for(None, None))


class TestMain(unittest.TestCase):
    """Runs main() with the database reads replaced, and checks the rows it writes."""

    def _run_main(self, held, nav):
        candidates = [("TECH", 0.9), ("UTIL", 0.8)]
        sectors = {"HELD": "Information Technology", "TECH": "Information Technology", "UTIL": "Utilities"}
        returns = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (60, 3)), columns=list(sectors))
        conn = MagicMock()
        with patch.object(stage4, "get_connection", return_value=conn), \
                patch.object(stage4, "_fetch_stage3_shortlist", return_value=candidates), \
                patch.object(stage4, "_fetch_held_long_positions", return_value=held), \
                patch.object(stage4, "_fetch_total_nav", return_value=nav), \
                patch.object(stage4, "_fetch_sectors", return_value=sectors), \
                patch.object(stage4, "_fetch_returns_matrix", return_value=returns), \
                patch.object(sys, "argv", ["stage4", "--score-date", SCORE_DATE.isoformat()]), \
                patch("builtins.print"):
            stage4.main()
        cur = conn.cursor.return_value.__enter__.return_value
        inserts = [c.args[1] for c in cur.execute.call_args_list if "INSERT INTO correlation_filtered" in c.args[0]]
        return {row[0]: {"sector_cap_flag": row[3], "final_rank": row[5]} for row in inserts}

    def test_sector_cap_is_a_share_of_nav(self):
        held = [("HELD", Decimal("149500"))]
        rows = self._run_main(held, nav=1_000_000.0)
        self.assertEqual(rows["TECH"], {"sector_cap_flag": True, "final_rank": None})
        self.assertEqual(rows["UTIL"], {"sector_cap_flag": False, "final_rank": 1})

        rows = self._run_main(held, nav=2_000_000.0)
        self.assertEqual(rows["TECH"], {"sector_cap_flag": False, "final_rank": 1})

    def test_stops_when_there_are_holdings_but_no_nav_to_cap_against(self):
        with self.assertRaises(SystemExit):
            self._run_main([("HELD", Decimal("700"))], nav=None)

    def test_still_runs_before_the_fund_is_set_up(self):
        rows = self._run_main([], nav=None)
        self.assertEqual([r["final_rank"] for r in rows.values()], [1, 2])


if __name__ == "__main__":
    unittest.main()
