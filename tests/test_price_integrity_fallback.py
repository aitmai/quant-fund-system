"""Integration tests for PriceDataIntegrityError and automatic provider fallback."""

from datetime import date, timedelta
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

from src.providers import provider_factory
from src.providers.price_provider_base import (
    PriceBar,
    PriceDataIntegrityError,
    PriceProviderError,
)
from src.providers.tiingo_provider import TiingoProvider
from src.providers.yfinance_provider import YFinanceProvider


def _fake_conn(active_provider="yfinance"):
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchone.return_value = (active_provider,)
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn


class TestPriceIntegrityFallback(unittest.TestCase):
    def setUp(self):
        provider_factory.reset_circuit_breaker()
        self.today = date.today()
        self.d1 = self.today - timedelta(days=2)
        self.d2 = self.today - timedelta(days=1)

    def tearDown(self):
        provider_factory.reset_circuit_breaker()

    def test_integrity_error_triggers_fallback_to_secondary_provider(self):
        """If active provider returns data failing integrity, fallback to secondary provider."""
        conn = _fake_conn(active_provider="yfinance")

        # Mock yfinance to fail data integrity check (e.g. inverted OHLC)
        mock_yf_instance = MagicMock()
        mock_yf_instance.fetch_history.side_effect = PriceDataIntegrityError(
            "yfinance: market data integrity check failed for AAPL: OHLC inversion"
        )

        # Mock Tiingo fallback to return valid clean bars
        mock_tiingo_instance = MagicMock()
        mock_tiingo_instance.fetch_history.return_value = [
            PriceBar("AAPL", self.d1, 150.0, 155.0, 149.0, 153.0, 153.0, 100000)
        ]

        with patch.dict(
            provider_factory.PROVIDER_CLASSES,
            {
                "yfinance": MagicMock(return_value=mock_yf_instance),
                "tiingo": MagicMock(return_value=mock_tiingo_instance),
            },
        ):
            bars, provider_used = provider_factory.fetch_with_fallback(conn, "AAPL", self.d1, self.d2)

        self.assertEqual(provider_used, "tiingo")
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].close, 153.0)

    def test_both_providers_failing_integrity_raises_error(self):
        """If both active and fallback providers fail data integrity, raise PriceProviderError."""
        conn = _fake_conn(active_provider="yfinance")

        mock_yf_instance = MagicMock()
        mock_yf_instance.fetch_history.side_effect = PriceDataIntegrityError(
            "yfinance: integrity failed"
        )

        mock_tiingo_instance = MagicMock()
        mock_tiingo_instance.fetch_history.side_effect = PriceDataIntegrityError(
            "tiingo: integrity failed"
        )

        with patch.dict(
            provider_factory.PROVIDER_CLASSES,
            {
                "yfinance": MagicMock(return_value=mock_yf_instance),
                "tiingo": MagicMock(return_value=mock_tiingo_instance),
            },
        ):
            with self.assertRaises(PriceProviderError) as ctx:
                provider_factory.fetch_with_fallback(conn, "AAPL", self.d1, self.d2)

        self.assertIn("integrity failed", str(ctx.exception))

    @patch("src.providers.tiingo_provider.requests.get")
    def test_tiingo_provider_raises_integrity_error_on_parse_drops(self, mock_get):
        """TiingoProvider raises PriceDataIntegrityError when malformed rows are discarded."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        # 3 rows: 2 valid, 1 with malformed date
        mock_resp.json.return_value = [
            {"date": f"{self.d1.isoformat()}T00:00:00.000Z", "open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0, "adjClose": 102.0, "volume": 500},
            {"date": "NOT-A-DATE", "open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0, "adjClose": 102.0, "volume": 500},
            {"date": f"{self.d2.isoformat()}T00:00:00.000Z", "open": 102.0, "high": 106.0, "low": 101.0, "close": 104.0, "adjClose": 104.0, "volume": 600},
        ]
        mock_get.return_value = mock_resp

        provider = TiingoProvider(api_key="mock-key")
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            provider.fetch_history("AAPL", self.d1, self.d2)

        self.assertTrue(ctx.exception.retryable)
        self.assertIn("discarded 1 malformed row(s)", str(ctx.exception))

    @patch("src.providers.tiingo_provider.requests.get")
    def test_tiingo_provider_raises_integrity_error_on_all_malformed(self, mock_get):
        """TiingoProvider raises PriceDataIntegrityError when all returned rows fail parsing."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        # All rows malformed
        mock_resp.json.return_value = [
            {"date": "CORRUPT-DATE-1"},
            {"date": "CORRUPT-DATE-2"},
        ]
        mock_get.return_value = mock_resp

        provider = TiingoProvider(api_key="mock-key")
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            provider.fetch_history("AAPL", self.d1, self.d2)

        self.assertTrue(ctx.exception.retryable)
        self.assertIn("0 valid bars could be parsed", str(ctx.exception))

    @patch("src.providers.yfinance_provider.yf.Ticker")
    def test_yfinance_provider_raises_integrity_error_on_corrupted_ohlc(self, mock_ticker):
        """YFinanceProvider raises PriceDataIntegrityError when bars violate High >= Low."""
        ts = pd.Timestamp(self.d1)
        mock_df = pd.DataFrame(
            [{"Open": 100.0, "High": 90.0, "Low": 110.0, "Close": 95.0, "Adj Close": 95.0, "Volume": 1000}],
            index=[ts],
        )
        mock_ticker.return_value.history.return_value = mock_df

        provider = YFinanceProvider()
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            provider.fetch_history("AAPL", self.d1, self.d1)

        self.assertTrue(ctx.exception.retryable)
        self.assertIn("OHLC inversion", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
