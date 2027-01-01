import unittest
from datetime import date
from unittest.mock import patch

from scripts import rebuild_after_price_repair
from src.market_calendar import trading_days
from src.scoring import price_health
from src.scoring.price_health import IncompletePriceHistoryError
from tests.postgres_case import PostgresTestCase

LATEST = date(2026, 12, 18)
SINCE = date(2026, 9, 1)
BEFORE_ANY_DAMAGE, LABEL_WINDOW_HITS_DAMAGE, AFTER_DAMAGE = date(2026, 7, 1), date(2026, 8, 20), date(2026, 9, 14)
WRONG = 999


@patch.object(price_health, "last_completed_session", lambda: LATEST)
class TestRebuild(PostgresTestCase):
    def setUp(self):
        super().setUp()
        start = date(2025, 6, 2)
        days = trading_days(start, LATEST)
        for ticker, daily_gain in (("AAA", 0.1), ("BBB", 0.2)):
            self.query("INSERT INTO universe (ticker, sector, added_date) VALUES (%s, 'Tech', %s)", (ticker, start))
            self.query("INSERT INTO universe_changes (ticker, change_type, change_date) VALUES (%s, 'added', %s)",
                       (ticker, start))
            for i, day in enumerate(days):
                price = 100 + i * daily_gain
                self.query("INSERT INTO price_history (ticker, date, close, adj_close) VALUES (%s, %s, %s, %s)",
                           (ticker, day, price, price))
            for day in (BEFORE_ANY_DAMAGE, LABEL_WINDOW_HITS_DAMAGE, AFTER_DAMAGE):
                self.query("INSERT INTO factor_scores (ticker, score_date, run_id) VALUES (%s, %s, 'old')",
                           (ticker, day))
                self.query("INSERT INTO training_labels VALUES (%s, %s, 21, %s, 0)", (ticker, day, WRONG))

    def new_scores(self):
        return self.query("""SELECT score_date, COUNT(momentum_z) FROM factor_scores
                             WHERE run_id <> 'old' GROUP BY score_date""")

    def dates_with_wrong_labels(self):
        rows = self.query("SELECT DISTINCT score_date FROM training_labels WHERE forward_return_pct = %s ORDER BY 1",
                          (WRONG,))
        return [day for day, in rows]

    def test_preview_writes_nothing(self):
        rebuild_after_price_repair.rebuild(self.conn, SINCE, apply=False)
        self.assertEqual(self.new_scores(), [])
        self.assertEqual(len(self.dates_with_wrong_labels()), 3)

    def test_apply_rebuilds_only_what_the_damage_reached(self):
        failed = rebuild_after_price_repair.rebuild(self.conn, SINCE, apply=True)
        self.assertEqual(failed, 0)
        self.assertEqual(self.new_scores(), [(AFTER_DAMAGE, 2)])
        self.assertEqual(self.dates_with_wrong_labels(), [BEFORE_ANY_DAMAGE])
        self.assertEqual(self.query("SELECT COUNT(*) FROM factor_scores WHERE run_id = 'old'"), [(6,)])

    def test_refuses_while_prices_are_still_incomplete(self):
        self.query("DELETE FROM price_history WHERE date BETWEEN '2026-10-01' AND '2026-10-31'")
        with self.assertRaises(IncompletePriceHistoryError):
            rebuild_after_price_repair.rebuild(self.conn, SINCE, apply=True)
        self.assertEqual(self.new_scores(), [])


if __name__ == "__main__":
    unittest.main()
