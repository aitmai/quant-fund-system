import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from src.providers.corporate_actions_provider import fetch_reported_actions
from src.providers.price_provider_base import PriceProviderError


def frame(rows):
    index = pd.DatetimeIndex([r[0] for r in rows], tz="America/New_York")
    return pd.DataFrame({"Dividends": [r[1] for r in rows], "Stock Splits": [r[2] for r in rows]}, index=index)


@patch("src.providers.corporate_actions_provider.yf.Ticker")
class TestFetchReportedActions(unittest.TestCase):
    def test_restores_dividends_paid_before_a_split(self, ticker):
        ticker.return_value.history.return_value = frame([
            ("2024-03-05", 0.004, 0.0), ("2024-06-10", 0.0, 10.0), ("2024-06-11", 0.01, 0.0),
        ])
        actions = fetch_reported_actions("NVDA", date(2024, 1, 2))
        self.assertEqual([(s.ex_date, s.ratio) for s in actions.splits], [(date(2024, 6, 10), 10.0)])
        self.assertEqual([d.cash_per_share for d in actions.dividends], [0.04, 0.01])

    def test_stock_with_neither(self, ticker):
        ticker.return_value.history.return_value = frame([("2024-03-05", 0.0, 0.0)])
        actions = fetch_reported_actions("BRK-B", date(2024, 1, 2))
        self.assertEqual((actions.splits, actions.dividends), ([], []))

    def test_empty_response_is_an_error_not_no_actions(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame()
        with self.assertRaises(PriceProviderError):
            fetch_reported_actions("NVDA", date(2024, 1, 2))

    def test_request_failure_is_an_error(self, ticker):
        ticker.return_value.history.side_effect = TimeoutError("slow")
        with self.assertRaises(PriceProviderError):
            fetch_reported_actions("NVDA", date(2024, 1, 2))


if __name__ == "__main__":
    unittest.main()
