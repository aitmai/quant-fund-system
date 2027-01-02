"""
The ledger has to add up: cash (compute_portfolio_snapshot) and profit
(record_trade) are computed separately, so NAV - starting capital must equal
realized + unrealized P&L, commissions included.
"""

import unittest
from datetime import date
from unittest import mock

from scripts import record_trade
from scripts.compute_portfolio_snapshot import _compute_cash_balance
from scripts.record_trade import _record_buy, _record_sell

CAPITAL = 10_000.0
DAY = date(2026, 1, 5)


class Ledger:
    """In-memory stand-in for the three tables the two scripts touch (one ticker)."""

    def __init__(self):
        self.trades, self.realized, self.position, self._row = [], [], None, None

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("SELECT quantity, avg_cost_basis"):
            p = self.position
            self._row = p and (p["qty"], p["avg"], DAY)
        elif sql.startswith("INSERT INTO positions"):
            self.position = {"qty": params[2], "avg": params[3], "value": params[5], "unrealized": params[6]}
        elif sql.startswith("UPDATE positions"):
            self.position.update(qty=params[0], value=params[2], unrealized=params[3])
        elif sql.startswith("DELETE FROM positions"):
            self.position = None
        elif sql.startswith("INSERT INTO realized_pnl"):
            self.realized.append(params[7])
        elif "FROM trades" in sql:
            self._row = (sum(-(q * p + c) if side == "buy" else q * p - c for side, q, p, c in self.trades),)
        else:
            raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self):
        return self._row

    def trade(self, side, qty, price, commission):
        self.trades.append((side, qty, price, commission))
        if side == "buy":
            _record_buy(self, "AAPL", "long", qty, price, DAY, commission)
        else:
            _record_sell(self, "AAPL", "long", qty, price, DAY, commission)

    def nav_change(self):
        held = self.position["value"] if self.position else 0.0
        return _compute_cash_balance(self, CAPITAL) + held - CAPITAL

    def reported_pnl(self):
        open_pnl = self.position["unrealized"] if self.position else 0.0
        return sum(self.realized) + open_pnl


class RecordTradeAccountingTest(unittest.TestCase):
    def test_round_trip_at_one_price_loses_both_commissions(self):
        ledger = Ledger()
        ledger.trade("buy", 10, 100.0, 5.0)
        ledger.trade("sell", 10, 100.0, 5.0)
        self.assertAlmostEqual(ledger.realized[0], -10.0)
        self.assertAlmostEqual(ledger.reported_pnl(), ledger.nav_change())

    def test_adds_up_after_every_fill_including_partial_sells(self):
        ledger = Ledger()
        for fill in [("buy", 10, 100.0, 4.0), ("buy", 5, 130.0, 3.0), ("sell", 6, 125.0, 2.0),
                     ("buy", 3, 90.0, 1.0), ("sell", 12, 110.0, 2.5)]:
            ledger.trade(*fill)
            with self.subTest(fill=fill):
                self.assertAlmostEqual(ledger.reported_pnl(), ledger.nav_change())

    def test_command_line_commission_reaches_cost_basis(self):
        conn = mock.MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchone.side_effect = [(DAY,), None]  # fund start date, no open position
        argv = ["record_trade.py", "--ticker", "AAPL", "--side", "buy", "--sleeve", "long",
                "--instrument-type", "equity", "--quantity", "10", "--price", "100",
                "--commission", "5", "--trade-date", "2026-01-05"]
        with mock.patch("sys.argv", argv), \
                mock.patch.object(record_trade, "get_connection", return_value=conn), \
                mock.patch.object(record_trade, "JobRun") as job_run, mock.patch("builtins.print"):
            job_run.return_value.__enter__.return_value.run_id = "run-1"
            record_trade.main()
        inserted = [c.args[1] for c in cur.execute.call_args_list if "INSERT INTO positions" in c.args[0]]
        self.assertAlmostEqual(inserted[0][3], 100.5)


if __name__ == "__main__":
    unittest.main()
