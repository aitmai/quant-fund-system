"""Dollar amounts written by scripts/record_trade.py for each instrument type."""

import sys
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import scripts.record_trade as record_trade


class FakeCursor:
    """Answers the script's two SELECTs and records every write."""

    def __init__(self, position=None):
        self.position = position
        self.writes = []
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("SELECT fund_start_date"):
            self._row = (date(2026, 1, 1),)
        elif sql.startswith("SELECT quantity"):
            self._row = self.position
        else:
            self.writes.append((sql, params))

    def fetchone(self):
        return self._row

    def params_for(self, prefix):
        return next(params for sql, params in self.writes if sql.startswith(prefix))


def _record(instrument_type, side, quantity, price, position=None, commission="0"):
    cursor = FakeCursor(position)
    conn = MagicMock()
    conn.cursor.return_value = cursor
    argv = [
        "record_trade.py", "--ticker", "SPY", "--side", side,
        "--sleeve", "long" if instrument_type == "equity" else "hedge",
        "--instrument-type", instrument_type, "--quantity", str(quantity), "--price", str(price),
        "--commission", commission, "--trade-date", "2026-12-23",
    ]
    with patch.object(record_trade, "get_connection", return_value=conn), patch.object(sys, "argv", argv):
        record_trade.main()
    return cursor


OPENED = date(2026, 12, 1)


class TestSpyPut(unittest.TestCase):
    def test_buy_records_the_full_premium(self):
        cursor = _record("spy_put", "buy", 10, 5)
        self.assertEqual(cursor.params_for("INSERT INTO trades")[8], 5000)
        _t, _s, qty, avg_cost, _p, market_value, unrealized, _d = cursor.params_for("INSERT INTO positions")
        self.assertEqual((qty, avg_cost, market_value, unrealized), (10, 5, 5000, 0))

    def test_adding_to_a_put_reports_unrealized_gain_in_dollars(self):
        cursor = _record("spy_put", "buy", 10, 8, position=(10, 5, OPENED))
        _t, _s, qty, avg_cost, _p, market_value, unrealized, _d = cursor.params_for("INSERT INTO positions")
        self.assertEqual((qty, avg_cost, market_value, unrealized), (20, 6.5, 16000, 3000))

    def test_sell_records_the_full_profit(self):
        cursor = _record("spy_put", "sell", 10, 8, position=(10, 5, OPENED), commission="13")
        pnl = cursor.params_for("INSERT INTO realized_pnl")
        self.assertEqual(pnl[5:8], (5000, 8000, 2987))
        self.assertAlmostEqual(pnl[8], 59.74)

    def test_partial_sell_values_what_is_left(self):
        cursor = _record("spy_put", "sell", 4, 8, position=(10, 5, OPENED))
        qty, _price, market_value, unrealized = cursor.params_for("UPDATE positions")[:4]
        self.assertEqual((qty, market_value, unrealized), (6, 4800, 1800))


class TestEquityIsUnchanged(unittest.TestCase):
    def test_buy_and_sell(self):
        self.assertEqual(_record("equity", "buy", 10, 5).params_for("INSERT INTO trades")[8], 50)
        sold = _record("equity", "sell", 10, 8, position=(10, 5, OPENED))
        self.assertEqual(sold.params_for("INSERT INTO realized_pnl")[5:8], (50, 80, 30))


if __name__ == "__main__":
    unittest.main()
