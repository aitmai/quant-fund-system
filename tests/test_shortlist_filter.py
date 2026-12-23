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


if __name__ == "__main__":
    unittest.main()
