import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd

from src.scoring import run_factor_scoring


class TestRunFactorScoringDeciles(unittest.TestCase):
    @patch("src.scoring.run_factor_scoring.data_fetch")
    def test_upsert_row_carries_deciles_and_nulls_for_unscored(self, mock_data_fetch):
        # 10 Tech tickers with price history for momentum/lowvol, and
        # one extra ticker (ZZZ) with no data at all: ZZZ's row must
        # still be written, with NULL deciles -- never an imputed rank.
        tickers = [f"T{i}" for i in range(10)] + ["ZZZ"]
        mock_data_fetch.fetch_active_universe.return_value = pd.DataFrame(
            [(t, "Tech") for t in tickers], columns=["ticker", "sector"]
        )
        dates = pd.date_range("2024-01-01", periods=300)
        frames = []
        for i, t in enumerate(tickers[:10]):
            prices = [100.0 + i] * 300
            prices[-253] = 100.0
            prices[-22] = 150.0 + i
            frames.append(pd.DataFrame({
                "ticker": [t] * 300, "date": dates,
                "close": prices, "adj_close": prices, "price": prices,
            }))
        mock_data_fetch.fetch_price_panel.return_value = pd.concat(frames)
        mock_data_fetch.fetch_latest_fundamentals.return_value = pd.DataFrame(
            columns=["ticker", "report_date", "filed_date", "roe", "ev_ebitda",
                     "fcf_yield", "debt_equity", "earnings_variance"]
        )
        conn = MagicMock()
        cursor = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor

        run_factor_scoring.run(conn, score_date=date(2026, 7, 13))

        rows = cursor.executemany.call_args_list[0][0][1]
        by_ticker = {r[0]: r for r in rows}
        self.assertEqual(len(rows), 11)
        # Row layout: ticker, date, momentum_z, quality_z, value_z,
        # lowvol_z, momentum_decile, quality_decile, value_decile,
        # lowvol_decile, run_type, run_id
        for t in tickers[:10]:
            self.assertIsNotNone(by_ticker[t][6], t)   # momentum_decile
            self.assertTrue(1 <= by_ticker[t][6] <= 10, t)
            self.assertIsNotNone(by_ticker[t][9], t)   # lowvol_decile
        self.assertIsNone(by_ticker["ZZZ"][6])
        self.assertIsNone(by_ticker["ZZZ"][9])
        # Quality/value have no fundamentals here -> deciles NULL too.
        for t in tickers:
            self.assertIsNone(by_ticker[t][7], t)
            self.assertIsNone(by_ticker[t][8], t)


if __name__ == "__main__":
    unittest.main()
