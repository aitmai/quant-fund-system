import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from scripts.compute_portfolio_snapshot import _mark_long_sleeve_to_market
from src.portfolio.corporate_actions import Split


class TestMarkAcrossASplit(unittest.TestCase):
    def _mark(self, close, price_date):
        """Marks 50 NVDA shares (cost 100 each) and returns (price, value, pnl)."""
        cur = MagicMock()
        cur.fetchall.return_value = [("NVDA", 50, 100, 120)]
        cur.fetchone.return_value = (close, price_date)
        splits = {"NVDA": [Split(date(2024, 6, 10), 10.0)]}
        with patch("scripts.compute_portfolio_snapshot.ledger.fetch_splits", return_value=splits):
            _mark_long_sleeve_to_market(cur, date(2024, 6, 10), MagicMock())
        update = next(c for c in cur.execute.call_args_list if "UPDATE positions" in c[0][0])
        return update[0][1][:3]

    def test_close_from_before_the_split_does_not_inflate_the_position(self):
        self.assertEqual(self._mark(1200, date(2024, 6, 7)), (120, 6000, 1000))

    def test_close_from_after_the_split(self):
        self.assertEqual(self._mark(121, date(2024, 6, 10)), (121, 6050, 1050))


if __name__ == "__main__":
    unittest.main()
