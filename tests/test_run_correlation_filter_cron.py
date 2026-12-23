import unittest
from datetime import date, timedelta

from scripts import run_correlation_filter_cron
from tests.sqlite_pg import SqlitePriceDb

DAYS = [date(2026, 1, 5) + timedelta(days=i) for i in range(40)]
ADJUSTED = [100.0 + (i * 7) % 5 for i in range(40)]


class TestFetchReturnsMatrix(unittest.TestCase):
    def test_split_does_not_hide_a_near_duplicate(self):
        conn = SqlitePriceDb()
        self.addCleanup(conn.close)
        as_traded = [p * 10 if i < 30 else p for i, p in enumerate(ADJUSTED)]
        conn.add_bars("SPLT", DAYS, as_traded, ADJUSTED)
        conn.add_bars("TWIN", DAYS, ADJUSTED, ADJUSTED)
        with conn.cursor() as cur:
            returns = run_correlation_filter_cron._fetch_returns_matrix(cur, ["SPLT", "TWIN"], DAYS[-1], 60)
        self.assertAlmostEqual(returns.corr().loc["SPLT", "TWIN"], 1.0)


if __name__ == "__main__":
    unittest.main()
