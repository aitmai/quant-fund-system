import importlib.util
import sys
import unittest

import pandas as pd

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("study_hedge_sizing", "scripts/study_hedge_sizing.py")
study = importlib.util.module_from_spec(spec)
sys.modules["study_hedge_sizing"] = study
spec.loader.exec_module(study)

from src.hedge.black_scholes import put_delta


def _prices(closes, vol=0.16):
    days = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({"close": closes, "total_return": closes, "vol": vol}, index=days, dtype=float)


class TestStrikeForDelta(unittest.TestCase):
    def test_strike_has_the_requested_delta(self):
        strike = study.strike_for_delta(750, 37 / 365, 0.15)
        self.assertLess(strike, 750)
        self.assertAlmostEqual(put_delta(750, strike, 37 / 365, 0.15), -0.30)


class TestSimulate(unittest.TestCase):
    def test_no_hedge_moves_with_ninety_percent_of_the_stock(self):
        nav = study.simulate(_prices([100, 110]), study.RULES["no hedge"])
        self.assertAlmostEqual(nav.iloc[-1], 1_090_000)

    def test_stock_earns_dividends_but_options_use_the_raw_close(self):
        prices = _prices([100, 100])
        prices["total_return"] = [100, 101]
        nav = study.simulate(prices, study.RULES["no hedge"])
        self.assertAlmostEqual(nav.iloc[-1], 1_009_000)

    def test_flat_market_costs_each_rule_its_premium(self):
        flat = _prices([500] * 260)
        capped = study.simulate(flat, study.RULES["capped"]).iloc[-1]
        budget_only = study.simulate(flat, study.RULES["budget only"]).iloc[-1]
        self.assertLess(capped, study.INITIAL_NAV)
        self.assertLess(budget_only, capped)

    def test_a_crash_should_not_be_a_windfall_for_a_hedged_fund(self):
        crash = _prices([500, 350])
        no_hedge = study.simulate(crash, study.RULES["no hedge"]).iloc[-1]
        capped = study.simulate(crash, study.RULES["capped"]).iloc[-1]
        budget_only = study.simulate(crash, study.RULES["budget only"]).iloc[-1]
        self.assertAlmostEqual(no_hedge, 730_000)
        self.assertGreater(capped, no_hedge)             # the puts help
        self.assertLess(capped, study.INITIAL_NAV)       # but only offset losses
        self.assertGreater(budget_only, 2 * study.INITIAL_NAV)  # a short bet, not a hedge


class TestSummarize(unittest.TestCase):
    def test_worst_drop_is_measured_from_the_running_peak(self):
        nav = pd.Series([100, 120, 90, 130], index=pd.bdate_range("2024-01-01", periods=4), dtype=float)
        self.assertAlmostEqual(study.summarize(nav)["max_drawdown"], -0.25)
        self.assertIsNone(study.summarize(nav)["ruined_on"])

    def test_reports_the_first_day_ninety_percent_is_gone(self):
        days = pd.bdate_range("2024-01-01", periods=4)
        nav = pd.Series([100, 11, 9, 8], index=days, dtype=float)
        self.assertEqual(study.summarize(nav)["ruined_on"], days[2].date())


class TestStockPctMatchingDrawdown(unittest.TestCase):
    def test_finds_the_weight_with_that_drawdown(self):
        prices = _prices([100, 50])
        self.assertAlmostEqual(study.stock_pct_matching_drawdown(prices, -0.25), 0.5, places=2)

    def test_none_when_all_stock_never_fell_that_far(self):
        self.assertIsNone(study.stock_pct_matching_drawdown(_prices([100, 90]), -0.5))


if __name__ == "__main__":
    unittest.main()
