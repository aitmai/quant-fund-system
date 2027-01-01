import unittest

import numpy as np
import pandas as pd

from src.filtering.shortlist_filter import filter_shortlist


def independent_returns(tickers, days=60, seed=0):
    """Unrelated daily returns, so the correlation rule stays out of the way."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (days, len(tickers))), columns=list(tickers))


def ranked(*tickers):
    """Candidates as Stage 3 hands them over: best first."""
    return [(ticker, 1.0 - i / 100) for i, ticker in enumerate(tickers)]


def run_filter(candidates, held, sectors, returns=None, **overrides):
    if returns is None:
        returns = independent_returns(sorted({t for t, _ in candidates} | set(held)))
    settings = {
        "max_names_per_sector": 3,
        "max_sector_dollars": 150_000.0,
        "candidate_dollars": 1_000.0,
        "correlation_threshold": 0.85,
        "min_history_days": 30,
        **overrides,
    }
    return filter_shortlist(candidates, held, sectors, returns, **settings)


def accepted(decisions):
    return [d.ticker for d in decisions if d.final_rank is not None]


class TestCorrelationRule(unittest.TestCase):
    def test_lower_ranked_near_duplicate_is_dropped(self):
        returns = independent_returns(["AAA", "BBB"])
        returns["TWIN"] = returns["AAA"] * 1.01
        decisions = run_filter(ranked("AAA", "TWIN", "BBB"), {}, {}, returns)
        self.assertEqual(accepted(decisions), ["AAA", "BBB"])
        self.assertTrue(decisions[1].correlation_flag)
        self.assertIn("AAA", decisions[1].excluded_due_to)

    def test_near_duplicate_of_a_held_stock_is_dropped(self):
        returns = independent_returns(["HELD"])
        returns["TWIN"] = returns["HELD"] * 1.01
        decisions = run_filter(ranked("TWIN"), {"HELD": 1_000.0}, {}, returns)
        self.assertEqual(accepted(decisions), [])
        self.assertTrue(decisions[0].correlation_flag)

    def test_short_history_skips_the_correlation_rule_and_is_reported(self):
        returns = independent_returns(["AAA"])
        returns["NEW"] = returns["AAA"].where(returns.index >= 50)
        decisions = run_filter(ranked("AAA", "NEW"), {}, {}, returns)
        self.assertEqual(accepted(decisions), ["AAA", "NEW"])
        self.assertFalse(decisions[1].has_history)


class TestDailySectorLimit(unittest.TestCase):
    def test_one_sector_cannot_dominate_a_days_list(self):
        tickers = ["E1", "E2", "E3", "E4", "E5"]
        sectors = {**{t: "Energy" for t in tickers}, "U1": "Utilities"}
        decisions = run_filter(ranked(*tickers, "U1"), {}, sectors)
        self.assertEqual(accepted(decisions), ["E1", "E2", "E3", "U1"])
        self.assertTrue(decisions[3].sector_cap_flag)

    def test_ranks_are_consecutive_over_accepted_names(self):
        tickers = ["E1", "E2", "E3", "E4"]
        sectors = {**{t: "Energy" for t in tickers}, "U1": "Utilities"}
        decisions = run_filter(ranked(*tickers, "U1"), {}, sectors)
        self.assertEqual([d.final_rank for d in decisions], [1, 2, 3, None, 4])

    def test_held_stocks_do_not_use_up_the_daily_limit(self):
        held = {"E1": 700.0, "E2": 700.0, "E3": 700.0}
        sectors = {t: "Energy" for t in ("E1", "E2", "E3", "E4")}
        self.assertEqual(accepted(run_filter(ranked("E4"), held, sectors)), ["E4"])


class TestAlreadyHeld(unittest.TestCase):
    def test_held_stock_is_excluded_as_already_held_not_as_correlated(self):
        [decision] = run_filter(ranked("AAA"), {"AAA": 700.0}, {"AAA": "Energy"})
        self.assertIsNone(decision.final_rank)
        self.assertEqual(decision.excluded_due_to, "already_held")
        self.assertFalse(decision.correlation_flag)

    def test_held_stock_with_short_history_is_still_excluded(self):
        returns = independent_returns(["AAA"], days=5)
        [decision] = run_filter(ranked("AAA"), {"AAA": 700.0}, {"AAA": "Energy"}, returns)
        self.assertEqual(decision.excluded_due_to, "already_held")


class TestBookSectorCap(unittest.TestCase):
    """DESIGN.md §3 Stage 4: no sector above 15% of NAV, in dollars.
    The cap here is $150,000 and each candidate counts as $1,000."""

    SECTORS = {"HELD": "Energy", "E1": "Energy", "E2": "Energy", "U1": "Utilities"}

    def test_candidate_that_would_push_its_sector_over_the_cap_is_rejected(self):
        decisions = run_filter(ranked("E1", "U1"), {"HELD": 149_500.0}, self.SECTORS)
        self.assertEqual(accepted(decisions), ["U1"])
        self.assertTrue(decisions[0].sector_cap_flag)
        self.assertIn("Energy", decisions[0].excluded_due_to)

    def test_landing_exactly_on_the_cap_is_allowed(self):
        decisions = run_filter(ranked("E1"), {"HELD": 149_000.0}, self.SECTORS)
        self.assertEqual(accepted(decisions), ["E1"])

    def test_names_accepted_earlier_the_same_day_count_towards_the_cap(self):
        decisions = run_filter(ranked("E1", "E2"), {"HELD": 148_500.0}, self.SECTORS)
        self.assertEqual(accepted(decisions), ["E1"])

    def test_no_dollar_cap_when_nav_is_unknown(self):
        decisions = run_filter(ranked("E1"), {"HELD": 149_500.0}, self.SECTORS, max_sector_dollars=None)
        self.assertEqual(accepted(decisions), ["E1"])


class TestBuildingABook(unittest.TestCase):
    """Runs the filter day after day, buying what it accepts. A single-day
    test cannot show whether the fund is still able to buy next month."""

    def build_book(self, days, max_sector_dollars, buys_per_day=10):
        sectors = {f"S{s}_{i}": f"Sector {s}" for s in range(11) for i in range(20)}
        returns = independent_returns(sectors)
        rng = np.random.default_rng(1)
        held = {}
        for _ in range(days):
            todays_top_50 = ranked(*rng.permutation(sorted(sectors))[:50])
            decisions = run_filter(todays_top_50, held, sectors, returns, max_sector_dollars=max_sector_dollars)
            for ticker in accepted(decisions)[:buys_per_day]:
                held[ticker] = 1_000.0
        return held, sectors

    def test_fund_keeps_buying_past_three_names_per_sector(self):
        held, _ = self.build_book(days=10, max_sector_dollars=150_000.0)
        self.assertEqual(len(held), 100)  # 10 buys on each of 10 days; used to stop at 33

    def test_no_sector_ever_exceeds_the_dollar_cap(self):
        held, sectors = self.build_book(days=60, max_sector_dollars=8_000.0)
        totals = pd.Series(held).groupby(sectors).sum()
        self.assertEqual(totals.max(), 8_000.0)


if __name__ == "__main__":
    unittest.main()
