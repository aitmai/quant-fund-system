import io
import unittest
from contextlib import redirect_stdout
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from scripts import run_factor_report as script


def _conn(score_rows, price_rows):
    cur = MagicMock()
    cur.__enter__.return_value = cur
    cur.description = [(c,) for c in ("score_date", "ticker", "momentum_z", "quality_z", "value_z", "lowvol_z")]
    cur.fetchall.side_effect = [score_rows, price_rows]
    conn = MagicMock()
    conn.cursor.return_value = cur
    return conn


class TestLoadDbData(unittest.TestCase):
    def test_weekend_score_is_matched_to_the_prior_close(self):
        friday, monday, sunday = date(2024, 3, 1), date(2024, 3, 4), date(2024, 3, 3)
        scores, prices = script.load_db_data(
            _conn([(sunday, "AAA", Decimal("1.5"), None, None, Decimal("-0.5"))],
                  [(friday, "AAA", Decimal("10")), (monday, "AAA", Decimal("11"))]),
            friday, monday,
        )
        self.assertEqual(scores.loc[(pd.Timestamp(friday), "AAA"), "momentum_z"], 1.5)
        self.assertTrue(np.isnan(scores.loc[(pd.Timestamp(friday), "AAA"), "quality_z"]))
        self.assertEqual(prices.dtypes["AAA"], float)

    def test_empty_database_gives_a_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "no factor_scores or price_history"):
            script.load_db_data(_conn([], []), date(2020, 1, 1), date(2021, 1, 1))


class TestLoadPublicData(unittest.TestCase):
    MEMBERS = [
        {"ticker": "OLD", "sector": "Tech", "date_added": "1990-01-01"},
        {"ticker": "NEW", "sector": None, "date_added": "2025-06-01"},
    ]

    def _load(self, available):
        def download(tickers, **_):
            index = pd.bdate_range("2024-01-01", periods=3)
            frame = pd.DataFrame(1.0, index=index, columns=pd.MultiIndex.from_product([["Close"], tickers]))
            frame.loc[:, [("Close", t) for t in tickers if t not in available]] = np.nan  # what Yahoo does
            return frame

        with patch("src.universe.index_sources.fetch_sp500_constituents", return_value=self.MEMBERS), \
                patch("yfinance.download", side_effect=download), redirect_stdout(io.StringIO()):
            return script.load_public_data(date(2024, 1, 1), date(2024, 12, 31))

    def test_company_listed_after_the_end_date_is_not_a_failure(self):
        prices, sectors, _ = self._load({"OLD"})
        self.assertEqual(list(prices.columns), ["OLD"])
        self.assertEqual(sectors["NEW"], "Unknown")

    def test_stops_when_too_many_prices_are_missing(self):
        with self.assertRaisesRegex(RuntimeError, "throttling"):
            self._load({"NEW"})


if __name__ == "__main__":
    unittest.main()
