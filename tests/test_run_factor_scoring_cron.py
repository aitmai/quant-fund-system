import importlib.util
import sys
import unittest
from unittest.mock import MagicMock, patch

from src.scoring.price_health import IncompletePriceHistoryError

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("run_factor_scoring_cron", "scripts/run_factor_scoring_cron.py")
run_factor_scoring_cron = importlib.util.module_from_spec(spec)
sys.modules["run_factor_scoring_cron"] = run_factor_scoring_cron
spec.loader.exec_module(run_factor_scoring_cron)


@patch.object(sys, "argv", ["run_factor_scoring_cron.py"])
@patch.object(run_factor_scoring_cron, "get_connection")
@patch.object(run_factor_scoring_cron, "run_factor_scoring")
@patch.object(run_factor_scoring_cron, "check_price_history")
class TestPriceHealthGate(unittest.TestCase):
    def test_scores_when_prices_are_complete(self, check, scoring, get_connection):
        self.assertEqual(run_factor_scoring_cron.main(), 0)
        scoring.run.assert_called_once()

    def test_incomplete_prices_fail_the_job_and_write_no_scores(self, check, scoring, get_connection):
        check.side_effect = IncompletePriceHistoryError("Not scoring: 7/503")
        cursor = MagicMock()
        get_connection.return_value.cursor.return_value.__enter__.return_value = cursor

        self.assertEqual(run_factor_scoring_cron.main(), 1)

        scoring.run.assert_not_called()
        # The last thing written is the job_runs row, marked failed with the reason.
        _, status, message, _ = cursor.execute.call_args.args[1]
        self.assertEqual(status, "failed")
        self.assertIn("7/503", message)


if __name__ == "__main__":
    unittest.main()
