import unittest
from datetime import date

from src.portfolio.corporate_actions import (
    Dividend, LedgerError, Split, Trade,
    dividend_as_paid, dividend_cash, is_ordinary_split, marked_quantity, replay,
)

SPLIT_DAY = date(2024, 6, 10)  # NVDA 10:1
NVDA_SPLIT = Split(SPLIT_DAY, 10.0)


def buy(day, quantity, price):
    return Trade(day, "buy", quantity, price)


def sell(day, quantity, price):
    return Trade(day, "sell", quantity, price)


class TestIsOrdinarySplit(unittest.TestCase):
    def test_real_splits_are_applied(self):
        for ratio in (2, 3, 10, 50, 3 / 2, 5 / 4, 1 / 3, 1 / 8):
            self.assertTrue(is_ordinary_split(ratio), ratio)

    def test_spinoffs_reported_as_splits_are_not(self):
        # GE 2023, GE 2024, T 2022, NI 2015, DD 2019 (reverse split + spinoff)
        for ratio in (1.281, 1.253, 1.324, 2.545, 0.4725):
            self.assertFalse(is_ordinary_split(ratio), ratio)

    def test_nonsense_ratios_are_not(self):
        for ratio in (0, -2, 1):
            self.assertFalse(is_ordinary_split(ratio), ratio)


class TestReplay(unittest.TestCase):
    def test_split_keeps_total_cost(self):
        held = replay([buy(date(2024, 5, 1), 10, 1200)], [NVDA_SPLIT], SPLIT_DAY)
        self.assertAlmostEqual(held.quantity, 100)
        self.assertAlmostEqual(held.avg_cost, 120)

    def test_split_has_no_effect_before_its_ex_date(self):
        held = replay([buy(date(2024, 5, 1), 10, 1200)], [NVDA_SPLIT], date(2024, 6, 7))
        self.assertAlmostEqual(held.quantity, 10)

    def test_split_before_first_buy_is_ignored(self):
        held = replay([buy(date(2024, 7, 1), 10, 120)], [NVDA_SPLIT], date(2024, 8, 1))
        self.assertAlmostEqual(held.quantity, 10)

    def test_trades_on_the_ex_date_are_in_new_shares(self):
        trades = [buy(date(2024, 5, 1), 10, 1200), buy(SPLIT_DAY, 100, 130)]
        held = replay(trades, [NVDA_SPLIT], SPLIT_DAY)
        self.assertAlmostEqual(held.quantity, 200)
        self.assertAlmostEqual(held.avg_cost, 125)

    def test_all_split_shares_can_be_sold(self):
        trades = [buy(date(2024, 5, 1), 10, 1200), sell(date(2024, 7, 1), 100, 125)]
        self.assertEqual(replay(trades, [NVDA_SPLIT], date(2024, 7, 1)).quantity, 0)

    def test_partial_sale_leaves_average_cost_alone(self):
        trades = [buy(date(2024, 5, 1), 10, 100), sell(date(2024, 5, 2), 4, 150)]
        held = replay(trades, [], date(2024, 5, 2))
        self.assertAlmostEqual(held.quantity, 6)
        self.assertAlmostEqual(held.avg_cost, 100)

    def test_cost_restarts_after_a_full_exit(self):
        trades = [buy(date(2024, 1, 2), 5, 50), sell(date(2024, 2, 1), 5, 60), buy(date(2024, 3, 1), 5, 80)]
        held = replay(trades, [], date(2024, 3, 1))
        self.assertAlmostEqual(held.avg_cost, 80)
        self.assertEqual(held.opened, date(2024, 3, 1))

    def test_reverse_split(self):
        held = replay([buy(date(2021, 7, 1), 80, 13)], [Split(date(2021, 8, 2), 1 / 8)], date(2021, 8, 2))
        self.assertAlmostEqual(held.quantity, 10)
        self.assertAlmostEqual(held.avg_cost, 104)

    def test_selling_more_than_held_is_an_error(self):
        trades = [buy(date(2024, 5, 1), 10, 1200), sell(date(2024, 5, 2), 100, 120)]
        with self.assertRaises(LedgerError):
            replay(trades, [], date(2024, 5, 2))


class TestDividends(unittest.TestCase):
    EX = date(2024, 3, 5)

    def test_undoes_yahoo_restatement(self):
        self.assertAlmostEqual(dividend_as_paid(0.004, self.EX, [NVDA_SPLIT]), 0.04)

    def test_restatement_includes_spinoffs(self):
        # GE paid $0.08 on 2022-12-14; Yahoo now reports 0.049841.
        reported = [Split(date(2023, 1, 4), 1.281), Split(date(2024, 4, 2), 1.253)]
        self.assertAlmostEqual(dividend_as_paid(0.049841, date(2022, 12, 14), reported), 0.08, places=4)

    def test_earlier_split_does_not_change_a_later_dividend(self):
        self.assertAlmostEqual(dividend_as_paid(0.01, date(2024, 6, 11), [NVDA_SPLIT]), 0.01)

    def test_paid_on_shares_held_at_the_time(self):
        trades = [buy(date(2024, 1, 2), 10, 480)]
        dividends = [Dividend(self.EX, 0.04), Dividend(date(2024, 6, 11), 0.01)]
        cash = dividend_cash(trades, [NVDA_SPLIT], dividends, date(2024, 6, 30))
        self.assertAlmostEqual(cash, 10 * 0.04 + 100 * 0.01)

    def test_buying_on_the_ex_date_earns_nothing(self):
        self.assertEqual(dividend_cash([buy(self.EX, 10, 850)], [], [Dividend(self.EX, 1)], self.EX), 0)

    def test_selling_on_the_ex_date_still_earns_it(self):
        trades = [buy(date(2024, 1, 2), 10, 480), sell(self.EX, 10, 850)]
        self.assertAlmostEqual(dividend_cash(trades, [], [Dividend(self.EX, 1)], self.EX), 10)

    def test_sold_position_keeps_what_it_earned(self):
        trades = [buy(date(2024, 1, 2), 10, 480), sell(date(2024, 4, 1), 10, 900)]
        dividends = [Dividend(self.EX, 1), Dividend(date(2024, 6, 11), 1)]
        self.assertAlmostEqual(dividend_cash(trades, [], dividends, date(2024, 12, 31)), 10)

    def test_future_dividend_is_not_counted(self):
        trades = [buy(date(2024, 1, 2), 10, 480)]
        self.assertEqual(dividend_cash(trades, [], [Dividend(self.EX, 1)], date(2024, 3, 4)), 0)


class TestMarkedQuantity(unittest.TestCase):
    def test_old_price_is_paired_with_old_share_count(self):
        self.assertAlmostEqual(marked_quantity(100, [NVDA_SPLIT], date(2024, 6, 7)), 10)

    def test_new_price_is_paired_with_new_share_count(self):
        self.assertAlmostEqual(marked_quantity(100, [NVDA_SPLIT], SPLIT_DAY), 100)


if __name__ == "__main__":
    unittest.main()
