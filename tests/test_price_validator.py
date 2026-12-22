"""Unit tests for market-data integrity validation (PriceDataValidator)."""

from datetime import date, timedelta
import math
import unittest

from src.providers.price_provider_base import PriceBar, PriceDataIntegrityError
from src.providers.price_validator import validate_price_history


class TestPriceDataValidator(unittest.TestCase):
    def setUp(self):
        self.today = date.today()
        self.d1 = self.today - timedelta(days=2)
        self.d2 = self.today - timedelta(days=1)

    def test_valid_bars_pass_and_sort_chronologically(self):
        """Valid bars are accepted and sorted in ascending date order."""
        bars = [
            PriceBar("AAPL", self.d2, open=150.0, high=155.0, low=149.0, close=153.0, adj_close=153.0, volume=1000000),
            PriceBar("AAPL", self.d1, open=148.0, high=151.0, low=147.5, close=150.0, adj_close=150.0, volume=950000),
        ]
        validated = validate_price_history(
            bars=bars,
            ticker="AAPL",
            start_date=self.d1,
            end_date=self.d2,
            raw_row_count=2,
            rejected_parse_count=0,
            provider_name="test_provider",
        )
        self.assertEqual(len(validated), 2)
        self.assertEqual(validated[0].date, self.d1)
        self.assertEqual(validated[1].date, self.d2)

    def test_empty_bars_valid_when_raw_rows_also_zero(self):
        """A genuinely empty response (0 raw rows) returns [] without raising."""
        validated = validate_price_history(
            bars=[],
            ticker="AAPL",
            start_date=self.d1,
            end_date=self.d2,
            raw_row_count=0,
            rejected_parse_count=0,
            provider_name="test_provider",
        )
        self.assertEqual(validated, [])

    def test_all_raw_rows_malformed_raises_integrity_error(self):
        """If provider received raw rows but 0 bars survived, reject as data integrity error."""
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=[],
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d2,
                raw_row_count=50,
                rejected_parse_count=50,
                provider_name="test_provider",
            )
        self.assertTrue(ctx.exception.retryable)
        self.assertIn("0 valid bars could be parsed", str(ctx.exception))

    def test_partial_history_parse_drop_raises_integrity_error(self):
        """If raw rows were dropped during parsing, reject to prevent silent incomplete history."""
        bars = [
            PriceBar("AAPL", self.d1, open=150.0, high=155.0, low=149.0, close=153.0, adj_close=153.0, volume=1000000)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d2,
                raw_row_count=2,
                rejected_parse_count=1,
                provider_name="test_provider",
            )
        self.assertTrue(ctx.exception.retryable)
        self.assertIn("discarded 1 malformed row(s)", str(ctx.exception))

    def test_inverted_high_low_raises_integrity_error(self):
        """High < Low violates physical auction invariant."""
        bars = [
            PriceBar("AAPL", self.d1, open=150.0, high=140.0, low=155.0, close=145.0, adj_close=145.0, volume=1000)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d1,
                raw_row_count=1,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("OHLC inversion: high (140.0) < low (155.0)", str(ctx.exception))

    def test_open_exceeds_high_raises_integrity_error(self):
        """Open > High violates auction boundary."""
        bars = [
            PriceBar("AAPL", self.d1, open=160.0, high=155.0, low=145.0, close=150.0, adj_close=150.0, volume=1000)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d1,
                raw_row_count=1,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("open (160.0) > high (155.0)", str(ctx.exception))

    def test_close_below_low_raises_integrity_error(self):
        """Close < Low violates auction boundary."""
        bars = [
            PriceBar("AAPL", self.d1, open=150.0, high=155.0, low=145.0, close=140.0, adj_close=140.0, volume=1000)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d1,
                raw_row_count=1,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("close (140.0) < low (145.0)", str(ctx.exception))

    def test_negative_or_zero_close_price_raises_integrity_error(self):
        """Non-positive close prices break return and factor calculations."""
        for bad_close in [-10.0, 0.0]:
            with self.subTest(bad_close=bad_close):
                bars = [
                    PriceBar("AAPL", self.d1, open=10.0, high=15.0, low=5.0, close=bad_close, adj_close=bad_close, volume=1000)
                ]
                with self.assertRaises(PriceDataIntegrityError) as ctx:
                    validate_price_history(
                        bars=bars,
                        ticker="AAPL",
                        start_date=self.d1,
                        end_date=self.d1,
                        raw_row_count=1,
                        rejected_parse_count=0,
                        provider_name="test_provider",
                    )
                self.assertIn("Invalid close price", str(ctx.exception))

    def test_nan_or_inf_price_raises_integrity_error(self):
        """Non-finite prices (NaN, inf) must be rejected."""
        for bad_val in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(bad_val=bad_val):
                bars = [
                    PriceBar("AAPL", self.d1, open=10.0, high=15.0, low=5.0, close=bad_val, adj_close=bad_val, volume=1000)
                ]
                with self.assertRaises(PriceDataIntegrityError) as ctx:
                    validate_price_history(
                        bars=bars,
                        ticker="AAPL",
                        start_date=self.d1,
                        end_date=self.d1,
                        raw_row_count=1,
                        rejected_parse_count=0,
                        provider_name="test_provider",
                    )
                self.assertIn("Invalid close price", str(ctx.exception))

    def test_negative_volume_raises_integrity_error(self):
        """Negative trading volume is physically impossible."""
        bars = [
            PriceBar("AAPL", self.d1, open=150.0, high=155.0, low=149.0, close=153.0, adj_close=153.0, volume=-500)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d1,
                raw_row_count=1,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("Invalid volume (-500)", str(ctx.exception))

    def test_duplicate_date_raises_integrity_error(self):
        """Conflicting bars for the same calendar date must be rejected."""
        bars = [
            PriceBar("AAPL", self.d1, open=150.0, high=155.0, low=149.0, close=153.0, adj_close=153.0, volume=1000),
            PriceBar("AAPL", self.d1, open=151.0, high=156.0, low=150.0, close=154.0, adj_close=154.0, volume=2000),
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=self.d1,
                raw_row_count=2,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("Duplicate date", str(ctx.exception))

    def test_future_date_raises_integrity_error(self):
        """Bars dated in the future indicate clock skew or corrupt timestamps."""
        future_date = self.today + timedelta(days=2)
        bars = [
            PriceBar("AAPL", future_date, open=150.0, high=155.0, low=149.0, close=153.0, adj_close=153.0, volume=1000)
        ]
        with self.assertRaises(PriceDataIntegrityError) as ctx:
            validate_price_history(
                bars=bars,
                ticker="AAPL",
                start_date=self.d1,
                end_date=future_date,
                raw_row_count=1,
                rejected_parse_count=0,
                provider_name="test_provider",
            )
        self.assertIn("Future date", str(ctx.exception))

    def test_optional_fields_none_allowed_if_close_valid(self):
        """Respects PriceBar's contract: missing open, high, low, or volume is allowed if close is valid."""
        bars = [
            PriceBar("AAPL", self.d1, open=None, high=None, low=None, close=150.0, adj_close=None, volume=None)
        ]
        validated = validate_price_history(
            bars=bars,
            ticker="AAPL",
            start_date=self.d1,
            end_date=self.d1,
            raw_row_count=1,
            rejected_parse_count=0,
            provider_name="test_provider",
        )
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0].close, 150.0)


if __name__ == "__main__":
    unittest.main()
