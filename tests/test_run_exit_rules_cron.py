"""run_exit_rules_cron.run(): what gets saved, and when the run must fail."""

import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import scripts.run_exit_rules_cron as cron
from src.exits.rules import ExitConfig, Holding, Ranking

TODAY = date(2026, 12, 23)
OLD = date(2025, 6, 1)


class TestRun(unittest.TestCase):
    def _run(self, holdings, unpriced=(), rankings=None, last_check=None, drop=0.0):
        self.job = MagicMock(run_id="run-1")
        self.saved = None

        def save(cur, signals, today, run_id):
            self.saved = [(s.ticker, s.rule) for s in signals]

        with patch.multiple(
            cron,
            fetch_config=lambda cur: ExitConfig(4, -0.25, 50),
            fetch_holdings=lambda cur, today: (holdings, list(unpriced)),
            fetch_rankings=lambda cur, today: rankings,
            fetch_last_check=lambda cur, today: last_check,
            largest_one_day_drop=lambda cur, ticker, since: drop,
            save_signals=save,
        ):
            return cron.run(MagicMock(), self.job, TODAY)

    def test_saves_both_kinds_of_signal(self):
        self._run(
            [Holding("LOSS", 100, TODAY, 70), Holding("STALE", 100, OLD, 110), Holding("GOOD", 100, OLD, 150)],
            rankings={"GOOD": Ranking(3, 0.4), "STALE": Ranking(212, 0.05), "LOSS": Ranking(9, 0.3)},
        )
        self.assertEqual(self.saved, [("LOSS", "stop_loss"), ("STALE", "requalification")])

    def test_unpriced_holding_fails_the_run_but_keeps_other_signals(self):
        with self.assertRaisesRegex(RuntimeError, "stop-loss not checked: DARK"):
            self._run([Holding("LOSS", 100, TODAY, 70)], unpriced=["DARK"], rankings={})
        self.assertEqual(self.saved, [("LOSS", "stop_loss")])

    def test_due_check_without_rankings_fails_instead_of_flagging_everything(self):
        with self.assertRaisesRegex(RuntimeError, "no recent ml_rankings: AAA"):
            self._run([Holding("AAA", 100, OLD, 110)], rankings=None)
        self.assertEqual(self.saved, [])

    def test_missing_rankings_are_fine_when_no_check_is_due(self):
        self.assertEqual(self._run([Holding("AAA", 100, TODAY, 110)], rankings=None), [])

    def test_possible_split_is_noted(self):
        self._run([Holding("SPLT", 100, TODAY, 10)], rankings={}, drop=0.9)
        self.assertTrue(any("stock split" in c[0][0] for c in self.job.note.call_args_list))


if __name__ == "__main__":
    unittest.main()
