import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest.mock import MagicMock, patch

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location(
    "run_risk_sizing_cron", "scripts/run_risk_sizing_cron.py"
)
run_risk_sizing_cron = importlib.util.module_from_spec(spec)
sys.modules["run_risk_sizing_cron"] = run_risk_sizing_cron
spec.loader.exec_module(run_risk_sizing_cron)

apply_daily_budget = run_risk_sizing_cron.apply_daily_budget


class TestApplyDailyBudget(unittest.TestCase):
    def test_over_budget_total_equals_budget(self):
        self.assertAlmostEqual(sum(apply_daily_budget([500.0] * 10, 1000)), 1000.0)

    def test_over_budget_keeps_ratios_between_picks(self):
        calm, volatile = apply_daily_budget([3000.0, 1000.0], 1000)
        self.assertAlmostEqual(calm, 750.0)
        self.assertAlmostEqual(volatile, 250.0)

    def test_under_budget_is_unchanged_not_scaled_up(self):
        self.assertEqual(apply_daily_budget([300.0, 200.0], 1000), [300.0, 200.0])

    def test_exactly_on_budget_is_unchanged(self):
        self.assertEqual(apply_daily_budget([600.0, 400.0], 1000), [600.0, 400.0])

    def test_single_calm_stock_is_capped(self):
        self.assertAlmostEqual(apply_daily_budget([2000.0], 1000)[0], 1000.0)

    def test_invalid_budget_is_rejected(self):
        for budget in (0, -1, float("nan"), float("inf")):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                apply_daily_budget([500.0], budget)


class TestMain(unittest.TestCase):
    """Runs main() with the two reads faked and checks what is written."""

    def _run(self, vols, budget=1000.0):
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        accepted = [(ticker, rank) for rank, ticker in enumerate(vols, start=1)]
        mod = "run_risk_sizing_cron."
        with patch(mod + "get_connection", return_value=conn), \
                patch(mod + "JobRun"), \
                patch(mod + "_fetch_stage4_accepted", return_value=accepted), \
                patch(mod + "_fetch_realized_vol", side_effect=lambda c, t, d: vols[t]), \
                patch(mod + "BASE_DOLLAR_AMOUNT", 1000.0), \
                patch(mod + "TARGET_VOLATILITY", 0.15), \
                patch(mod + "DAILY_PICKS_COUNT", 10), \
                patch(mod + "DAILY_LONG_BUDGET_DOLLARS", budget), \
                patch.object(sys, "argv", ["x", "--score-date", "2026-07-15"]), \
                redirect_stdout(io.StringIO()):
            run_risk_sizing_cron.main()
        rows = {}
        for call in cur.execute.call_args_list:
            if "INSERT INTO daily_picks" in call.args[0]:
                ticker, trade_date, position_size, _, _, dollars, _, _ = call.args[1]
                self.assertEqual(trade_date, date(2026, 7, 16))
                rows[ticker] = (position_size, dollars)
        return rows

    def test_ten_picks_share_one_daily_budget(self):
        rows = self._run({f"T{i}": 0.30 for i in range(10)})
        self.assertEqual(len(rows), 10)
        for position_size, dollars in rows.values():
            self.assertAlmostEqual(position_size, 500.0)  # raw formula is still recorded
            self.assertAlmostEqual(dollars, 100.0)

    def test_each_pick_keeps_equal_risk_after_scaling(self):
        vols = {"CALM": 0.10, "MID": 0.20, "WILD": 0.60}
        rows = self._run(vols)
        risks = [rows[t][1] * vols[t] for t in vols]
        for risk in risks[1:]:
            self.assertAlmostEqual(risk, risks[0])

    def test_under_budget_day_writes_raw_size(self):
        rows = self._run({"WILD": 0.60})
        self.assertAlmostEqual(rows["WILD"][0], 250.0)
        self.assertAlmostEqual(rows["WILD"][1], 250.0)

    def test_skipped_ticker_does_not_use_budget(self):
        rows = self._run({"NEW": None, "A": 0.15, "B": 0.15})
        self.assertEqual(set(rows), {"A", "B"})
        self.assertAlmostEqual(sum(d for _, d in rows.values()), 1000.0)

    def test_higher_budget_restores_per_pick_sizing(self):
        rows = self._run({f"T{i}": 0.30 for i in range(10)}, budget=10_000.0)
        self.assertAlmostEqual(sum(d for _, d in rows.values()), 5000.0)


if __name__ == "__main__":
    unittest.main()
