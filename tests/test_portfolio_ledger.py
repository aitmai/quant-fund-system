import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

from src.portfolio_ledger import (
    Holding, Trade, cash_balance, is_historical, replay_holdings, sleeve_values,
)

AS_OF = date(2026, 7, 10)


def trade(side, quantity, price, ticker="AAPL", sleeve="long"):
    quantity, price = Decimal(str(quantity)), Decimal(str(price))
    return Trade(ticker, sleeve, side, quantity, quantity * price)


def as_row(t):
    return (t.ticker, t.sleeve, t.side, t.quantity, t.dollar_amount)


class TestReplayHoldings(unittest.TestCase):
    def test_no_trades_means_no_holdings(self):
        self.assertEqual(replay_holdings([]), {})

    def test_buys_add_up_and_keep_the_last_trade_price(self):
        holdings = replay_holdings([trade("buy", 10, 100), trade("buy", 5, 120)])
        self.assertEqual(holdings, {("AAPL", "long"): Holding(Decimal(15), Decimal(120))})

    def test_partial_sell_leaves_the_rest(self):
        holdings = replay_holdings([trade("buy", 10, 100), trade("sell", 4, 110)])
        self.assertEqual(holdings[("AAPL", "long")].quantity, Decimal(6))

    def test_fractional_shares_close_out_exactly(self):
        # 0.1 + 0.2 - 0.3 is not zero in floating point.
        trades = [trade("buy", 0.1, 100), trade("buy", 0.2, 100), trade("sell", 0.3, 100)]
        self.assertEqual(replay_holdings(trades), {})

    def test_same_ticker_in_both_sleeves_stays_separate(self):
        holdings = replay_holdings([
            trade("buy", 10, 600, ticker="SPY"),
            trade("buy", 2, 5, ticker="SPY", sleeve="hedge"),
        ])
        self.assertEqual(holdings[("SPY", "long")].quantity, Decimal(10))
        self.assertEqual(holdings[("SPY", "hedge")].quantity, Decimal(2))

    def test_unit_value_includes_a_contract_multiplier(self):
        put = Trade("SPY", "hedge", "buy", Decimal(2), Decimal(1000))  # 2 contracts x 100 x $5
        self.assertEqual(replay_holdings([put])[("SPY", "hedge")].last_trade_value, Decimal(500))

    def test_selling_more_than_held_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "only 10 were held"):
            replay_holdings([trade("buy", 10, 100), trade("sell", 11, 100)])


class TestSleeveValues(unittest.TestCase):
    def _values(self, trades, closes):
        cur, job = MagicMock(), MagicMock()
        cur.fetchall.side_effect = [[as_row(t) for t in trades], closes]
        return sleeve_values(cur, AS_OF, job), cur, job

    def test_long_uses_close_and_hedge_uses_last_trade(self):
        values, _, job = self._values(
            [trade("buy", 10, 100), trade("buy", 2, 5, ticker="SPY", sleeve="hedge")],
            [("AAPL", Decimal(130))],
        )
        self.assertEqual(values, {"long": 1300.0, "hedge": 10.0})
        job.note.assert_not_called()

    def test_missing_close_falls_back_to_last_trade_and_is_noted(self):
        values, _, job = self._values([trade("buy", 10, 100)], [])
        self.assertEqual(values["long"], 1000.0)
        self.assertIn("no price_history for AAPL", job.note.call_args[0][0])

    def test_every_query_is_limited_to_the_snapshot_date(self):
        _, cur, _ = self._values([trade("buy", 10, 100)], [("AAPL", Decimal(130))])
        for call in cur.execute.call_args_list:
            self.assertIn("date <= %s", call[0][0])
            self.assertIn(AS_OF, call[0][1])

    def test_empty_portfolio_is_worth_nothing(self):
        self.assertEqual(self._values([], [])[0], {"long": 0.0, "hedge": 0.0})


class TestCashAndHistory(unittest.TestCase):
    def test_cash_ignores_trades_after_the_date(self):
        cur = MagicMock()
        cur.fetchone.return_value = (Decimal("-1001.50"),)
        self.assertEqual(cash_balance(cur, Decimal(10000), AS_OF), 8998.5)
        sql, params = cur.execute.call_args[0]
        self.assertIn("WHERE trade_date <= %s", sql)
        self.assertEqual(params, (AS_OF,))

    def test_is_historical_returns_the_database_answer(self):
        for answer in (True, False):
            cur = MagicMock()
            cur.fetchone.return_value = (answer,)
            self.assertIs(is_historical(cur, AS_OF), answer)


if __name__ == "__main__":
    unittest.main()
