import unittest
from datetime import date

from src.exits.rules import (
    ExitConfig, Holding, Ranking, add_months, evaluate, requalification_date, requalification_due,
)

CONFIG = ExitConfig(min_hold_quarters=4, stop_loss=-0.25, shortlist_size=50)


def holding(price=100.0, bought=date(2025, 1, 15)):
    return Holding("AAA", 100.0, bought, price)


def rules(*args):
    return [s.rule for s in evaluate(*args)]


class TestStopLoss(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(rules(holding(75.0), Ranking(1, 0.9), False, CONFIG), ["stop_loss"])
        self.assertEqual(rules(holding(75.01), Ranking(1, 0.9), False, CONFIG), [])

    def test_ignores_minimum_hold(self):
        bought_yesterday = holding(60.0, bought=date(2026, 12, 22))
        self.assertEqual(rules(bought_yesterday, None, False, CONFIG), ["stop_loss"])

    def test_pnl_is_in_percent(self):
        self.assertAlmostEqual(evaluate(holding(60.0), None, False, CONFIG)[0].unrealized_pnl_pct, -40.0)


class TestRequalification(unittest.TestCase):
    def test_only_when_due(self):
        self.assertEqual(rules(holding(), Ranking(51, 0.1), False, CONFIG), [])
        self.assertEqual(rules(holding(), Ranking(51, 0.1), True, CONFIG), ["requalification"])

    def test_still_in_shortlist_is_kept(self):
        self.assertEqual(rules(holding(), Ranking(50, 0.1), True, CONFIG), [])

    def test_no_longer_ranked_is_flagged_without_inventing_a_rank(self):
        signal = evaluate(holding(), None, True, CONFIG)[0]
        self.assertEqual((signal.rule, signal.rank, signal.score), ("requalification", None, None))

    def test_both_rules_can_fire(self):
        self.assertEqual(rules(holding(50.0), Ranking(400, 0.01), True, CONFIG), ["stop_loss", "requalification"])


class TestQuarterlySchedule(unittest.TestCase):
    def test_nothing_is_due_inside_the_minimum_hold(self):
        self.assertIsNone(requalification_date(date(2025, 1, 15), date(2026, 1, 14), 4))
        self.assertEqual(requalification_date(date(2025, 1, 15), date(2026, 1, 15), 4), date(2026, 1, 15))

    def test_then_every_quarter(self):
        self.assertEqual(requalification_date(date(2025, 1, 15), date(2026, 4, 14), 4), date(2026, 1, 15))
        self.assertEqual(requalification_date(date(2025, 1, 15), date(2026, 4, 15), 4), date(2026, 4, 15))

    def test_checked_once_per_quarter(self):
        today = date(2026, 1, 20)
        self.assertTrue(requalification_due(holding(), today, None, CONFIG))
        self.assertTrue(requalification_due(holding(), today, date(2026, 1, 14), CONFIG))  # runs missed since the 15th
        self.assertFalse(requalification_due(holding(), today, date(2026, 1, 15), CONFIG))

    def test_unknown_purchase_date_is_never_due(self):
        self.assertFalse(requalification_due(holding(bought=None), date(2026, 1, 20), None, CONFIG))

    def test_month_end(self):
        self.assertEqual(add_months(date(2025, 11, 30), 3), date(2026, 2, 28))
        self.assertEqual(add_months(date(2025, 9, 15), 3), date(2025, 12, 15))


if __name__ == "__main__":
    unittest.main()
