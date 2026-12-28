import unittest

from src.providers.earnings_stability import relative_eps_variability


class TestRelativeEpsVariability(unittest.TestCase):
    def test_same_result_at_any_per_share_scale(self):
        low = relative_eps_variability([1.0, 1.1, 0.9, 1.0])
        high = relative_eps_variability([10.0, 11.0, 9.0, 10.0])
        self.assertAlmostEqual(low, 0.0707, places=4)
        self.assertAlmostEqual(low, high)

    def test_steadier_earnings_score_lower(self):
        steady = relative_eps_variability([10.0, 10.1, 9.9, 10.0])
        erratic = relative_eps_variability([0.1, 0.5, 0.2, 0.9])
        self.assertLess(steady, erratic)

    def test_steady_losses_match_steady_profits(self):
        losses = relative_eps_variability([-1.0, -1.1, -0.9, -1.0])
        profits = relative_eps_variability([1.0, 1.1, 0.9, 1.0])
        self.assertAlmostEqual(losses, profits)

    def test_stays_bounded_when_profits_and_losses_cancel(self):
        self.assertAlmostEqual(relative_eps_variability([1.0, -1.0, 1.0, -1.0]), 1.0)

    def test_all_zero_eps_is_missing(self):
        self.assertIsNone(relative_eps_variability([0.0, 0.0, 0.0, 0.0]))

    def test_needs_two_values(self):
        self.assertIsNone(relative_eps_variability([]))
        self.assertIsNone(relative_eps_variability([1.0]))

    def test_uses_only_the_last_four_values(self):
        self.assertEqual(relative_eps_variability([99.0, 1.0, 1.0, 1.0, 1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
