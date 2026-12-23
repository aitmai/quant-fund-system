import unittest
from datetime import date, timedelta

from scripts import run_risk_sizing_cron
from tests.sqlite_pg import SqlitePriceDb

DAYS = [date(2026, 1, 5) + timedelta(days=i) for i in range(30)]
ADJUSTED = [100.0 + (i % 2) for i in range(30)]


class TestFetchRealizedVol(unittest.TestCase):
    def setUp(self):
        self.conn = SqlitePriceDb()
        self.addCleanup(self.conn.close)

    def vol(self, ticker):
        with self.conn.cursor() as cur:
            return run_risk_sizing_cron._fetch_realized_vol(cur, ticker, DAYS[-1])

    def test_split_does_not_change_realized_vol(self):
        as_traded = [p * 10 if i < 20 else p for i, p in enumerate(ADJUSTED)]
        self.conn.add_bars("SPLT", DAYS, as_traded, ADJUSTED)
        self.conn.add_bars("CTRL", DAYS, ADJUSTED, ADJUSTED)
        self.assertAlmostEqual(self.vol("SPLT"), self.vol("CTRL"))

    def test_falls_back_to_close_when_adj_close_is_missing(self):
        self.conn.add_bars("NOADJ", DAYS, ADJUSTED, [None] * 30)
        self.conn.add_bars("CTRL", DAYS, ADJUSTED, ADJUSTED)
        self.assertAlmostEqual(self.vol("NOADJ"), self.vol("CTRL"))


if __name__ == "__main__":
    unittest.main()
