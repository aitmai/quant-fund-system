import importlib.util
import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.ingestion import fundamentals_ingestion, price_ingestion
from src.scoring import data_fetch
from src.universe.construct_universe import apply_liquidity_filters
from tests.universe_db import UniverseDb

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("run_universe_sync", "scripts/run_universe_sync.py")
run_universe_sync = importlib.util.module_from_spec(spec)
sys.modules["run_universe_sync"] = run_universe_sync
spec.loader.exec_module(run_universe_sync)


class TestUniverseSyncScript(unittest.TestCase):
    def setUp(self):
        self.db = UniverseDb(f"T{i:03d}" for i in range(503))

    def _run(self, constituent_count, *cli_args, liquidity_filter=None, russell_error=None):
        """Runs main() with an in-memory database, a faked S&P 500 list and an
        empty Russell 1000 list (what iShares returns today). The liquidity
        filter is faked too, unless one (or an error) is passed in."""
        rows = [{"ticker": f"T{i:03d}"} for i in range(constituent_count)]
        stderr = io.StringIO()
        with patch.object(run_universe_sync, "get_connection", return_value=self.db), \
             patch("src.universe.index_sources.fetch_sp500_constituents", return_value=rows), \
             patch("src.universe.index_sources.fetch_russell1000_constituents",
                   return_value=[], side_effect=russell_error), \
             patch.object(run_universe_sync, "apply_liquidity_filters", side_effect=liquidity_filter) as liquidity, \
             patch.object(sys, "argv", ["run_universe_sync.py", *cli_args]), \
             redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            liquidity.return_value = {"evaluated": 0, "deactivated": 0}
            exit_code = run_universe_sync.main()
        status, message = self.db.query("SELECT status, error_message FROM job_runs ORDER BY rowid")[-1]
        return exit_code, status, message, stderr.getvalue(), liquidity

    def test_failed_fetch_exits_nonzero_and_records_failed_job(self):
        exit_code, status, message, stderr, liquidity = self._run(0, "--apply-liquidity-filter")
        self.assertEqual(exit_code, 1)
        self.assertEqual(status, "failed")
        self.assertIn("UniverseSyncAborted", message)
        self.assertIn("universe sync failed", stderr)
        liquidity.assert_not_called()

    def _exit_code_as_command(self, constituent_count, *cli_args):
        """Runs the file itself, as GitHub Actions does, which only sees the
        process exit code."""
        rows = [{"ticker": f"T{i:03d}"} for i in range(constituent_count)]
        with patch("src.db.get_connection", return_value=self.db), \
             patch("src.universe.index_sources.fetch_sp500_constituents", return_value=rows), \
             patch("src.universe.index_sources.fetch_russell1000_constituents", return_value=[]), \
             patch.object(sys, "argv", ["run_universe_sync.py", *cli_args]), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as caught:
            runpy.run_path("scripts/run_universe_sync.py", run_name="__main__")
        return caught.exception.code

    def _workflow_commands(self):
        workflow = Path(".github/workflows/universe_sync.yml").read_text(encoding="utf-8")
        lines = [line.split() for line in workflow.splitlines()]
        return [line[2:] for line in lines if line[:2] == ["python", "scripts/run_universe_sync.py"]]

    def test_exit_code_when_run_as_a_script(self):
        self.assertEqual(self._exit_code_as_command(503), 0)
        self.assertEqual(self._exit_code_as_command(0), 1)

    def test_every_workflow_command_passes_and_fails_correctly(self):
        self.assertEqual(len(self._workflow_commands()), 2)
        for cli_args in self._workflow_commands():
            with self.subTest(cli_args=cli_args):
                self.assertEqual(self._exit_code_as_command(503, *cli_args), 0)
                self.assertEqual(self._exit_code_as_command(0, *cli_args), 1)
                self.assertEqual(len(self.db.active()), 503)

    def test_normal_sync_exits_zero_and_records_complete_job(self):
        exit_code, status, message, _, liquidity = self._run(500, "--apply-liquidity-filter")
        self.assertEqual((exit_code, status), (0, "complete"))
        self.assertIn("removed=3", message)
        liquidity.assert_called_once()

    def test_liquidity_filter_runs_only_when_asked_and_uses_the_given_floor(self):
        self._run(503)[-1].assert_not_called()
        liquidity = self._run(503, "--apply-liquidity-filter", "--min-avg-dollar-volume", "500000.5")[-1]
        liquidity.assert_called_once_with(self.db, min_avg_dollar_volume=500000.5)

    def test_allow_large_removal_flag_reaches_the_sync(self):
        self.assertEqual(self._run(400)[0], 1)
        exit_code, status, message, _, _ = self._run(400, "--allow-large-removal")
        self.assertEqual((exit_code, status), (0, "complete"))
        self.assertIn("removed=103", message)

    def test_skipped_removals_are_reported_but_do_not_fail_the_run(self):
        exit_code, status, message, stderr, _ = self._run(500, "--include-russell1000")
        self.assertEqual((exit_code, status), (0, "complete"))
        self.assertIn("WARNING", stderr)
        for text in (stderr, message):
            self.assertIn("possible removals skipped: 3", text)

    def test_connection_is_closed_whether_or_not_the_sync_aborts(self):
        for runs, (constituent_count, expected_exit) in enumerate(((503, 0), (0, 1)), start=1):
            with self.subTest(constituent_count=constituent_count):
                self.assertEqual(self._run(constituent_count)[0], expected_exit)
                self.assertEqual(self.db.close_count, runs)

    def test_aborted_run_explains_itself_in_the_log_and_the_job_record(self):
        _, status, message, stderr, _ = self._run(40)
        self.assertEqual(status, "failed")
        for text in (stderr, message):
            self.assertIn("463 of 503", text)
            self.assertIn("--allow-large-removal", text)

    def test_override_flag_does_not_accept_an_empty_list(self):
        before = self.db.snapshot()
        exit_code, status, _, _, _ = self._run(0, "--allow-large-removal")
        self.assertEqual((exit_code, status), (1, "failed"))
        self.assertEqual(self.db.changes_since(before), [])

    def test_run_with_nothing_to_fetch_fails(self):
        before = self.db.snapshot()
        for extra in ([], ["--include-russell1000"]):
            with self.subTest(extra=extra):
                exit_code, status, _, _, _ = self._run(503, "--no-sp500", *extra)
                self.assertEqual((exit_code, status), (1, "failed"))
                self.assertEqual(self.db.changes_since(before), [])

    def test_failed_month_then_good_month(self):
        self.assertEqual(self._run(0)[0], 1)
        self.assertEqual(len(self.db.active()), 503)
        self.assertEqual(self._run(502)[0], 0)
        self.assertEqual(self.db.history(), [("T502", "removed")])
        self.assertEqual(
            self.db.query("SELECT status FROM job_runs ORDER BY rowid"), [("failed",), ("complete",)]
        )

    def test_manual_override_is_traceable(self):
        self._run(400, "--manual", "--triggered-by", "alice", "--allow-large-removal")
        self.assertEqual(
            self.db.query("SELECT stage, run_type, triggered_by FROM job_runs"),
            [("universe_sync", "manual", "alice")],
        )
        self.assertEqual(self.db.query("SELECT DISTINCT detected_by FROM universe_changes"), [("manual",)])

    def test_database_error_fails_the_run_without_partial_changes(self):
        self.db.fail_when_logging("removed")
        before = self.db.snapshot()
        exit_code, status, message, _, _ = self._run(500)
        self.assertEqual((exit_code, status), (1, "failed"))
        self.assertIn("disk full", message)
        self.assertEqual(self.db.changes_since(before), [])

    def test_scheduled_workflow_keeps_the_guard_on(self):
        workflow = Path(".github/workflows/universe_sync.yml").read_text(encoding="utf-8")
        self.assertTrue(self._workflow_commands())
        for bypass in ("--allow-large-removal", "continue-on-error", "|| true"):
            self.assertNotIn(bypass, workflow)

    def test_default_liquidity_floor_is_one_million_dollars(self):
        liquidity = self._run(503, "--apply-liquidity-filter")[-1]
        liquidity.assert_called_once_with(self.db, min_avg_dollar_volume=1_000_000)

    def test_monthly_job_runs_both_steps(self):
        self.db.add_prices("T000", close=10, volume=1_000, days=40)
        exit_code, status, message, _, _ = self._run(
            502, "--apply-liquidity-filter", liquidity_filter=apply_liquidity_filters
        )
        self.assertEqual((exit_code, status), (0, "complete"))
        self.assertEqual(self.db.history(), [("T502", "removed"), ("T000", "removed")])
        self.assertIn("liquidity_evaluated=1 liquidity_deactivated=1", message)

    def test_aborted_sync_does_not_go_on_to_filter(self):
        self.db.add_prices("T000", close=10, volume=1_000, days=40)
        before = self.db.snapshot()
        self._run(0, "--apply-liquidity-filter", liquidity_filter=apply_liquidity_filters)
        self.assertEqual(self.db.changes_since(before), [])

    def test_liquidity_filter_error_fails_the_run(self):
        exit_code, status, message, _, _ = self._run(
            502, "--apply-liquidity-filter", liquidity_filter=RuntimeError("filter broke")
        )
        self.assertEqual((exit_code, status), (1, "failed"))
        self.assertIn("filter broke", message)
        self.assertEqual(self.db.history(), [("T502", "removed")])  # the finished sync is kept

    def test_unexpected_download_error_fails_the_run(self):
        before = self.db.snapshot()
        exit_code, status, message, _, _ = self._run(
            502, "--include-russell1000", russell_error=RuntimeError("unexpected")
        )
        self.assertEqual((exit_code, status), (1, "failed"))
        self.assertIn("RuntimeError: unexpected", message)
        self.assertEqual(self.db.changes_since(before), [])

    def test_normal_run_prints_no_warning(self):
        self.assertEqual(self._run(500)[3], "")

    def test_manual_run_is_not_an_override(self):
        before = self.db.snapshot()
        exit_code, status, _, _, _ = self._run(400, "--manual", "--triggered-by", "alice")
        self.assertEqual((exit_code, status), (1, "failed"))
        self.assertEqual(self.db.changes_since(before), [])

    def test_a_single_skipped_removal_is_reported(self):
        self.assertIn("possible removals skipped: 1", self._run(502, "--include-russell1000")[3])

    def test_empty_russell_list_with_nothing_to_skip_adds_no_warning(self):
        self.assertEqual(self._run(503, "--include-russell1000")[3], "")

    def test_filter_still_runs_after_an_empty_russell_list(self):
        self._run(500, "--include-russell1000", "--apply-liquidity-filter")[-1].assert_called_once()

    # What the guard protects: every later stage reads this list.

    def _queues(self):
        for stage in (price_ingestion, fundamentals_ingestion):
            stage.seed_new_tickers(self.db)
            yield {row[0] for row in stage.get_candidates(self.db, 1000)}

    def test_outage_leaves_every_stock_in_the_download_queues(self):
        self._run(0)
        self.assertEqual([len(queue) for queue in self._queues()], [503, 503])

    def test_outage_leaves_scoring_with_the_full_list(self):
        self._run(0)
        self.assertEqual(len(data_fetch.fetch_active_universe(self.db)), 503)

    def test_stock_that_really_left_is_no_longer_downloaded_or_scored(self):
        self.assertTrue(all("T502" in queue for queue in self._queues()))
        self._run(502)
        self.assertFalse(any("T502" in queue for queue in self._queues()))
        self.assertNotIn("T502", set(data_fetch.fetch_active_universe(self.db)["ticker"]))


if __name__ == "__main__":
    unittest.main()
