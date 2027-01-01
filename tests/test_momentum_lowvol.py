import unittest
from datetime import date, timedelta

import pandas as pd

from src.scoring.momentum_lowvol import (
    LOWVOL_MIN_ROWS,
    MAX_PRICE_AGE_DAYS,
    MOMENTUM_MIN_ROWS,
    compute_momentum_and_lowvol,
    find_stale_tickers,
)

AS_OF = date(2024, 12, 31)


def _price_panel(ticker: str, prices: list, end: date = AS_OF) -> pd.DataFrame:
    dates = [end - timedelta(days=i) for i in reversed(range(len(prices)))]
    return pd.DataFrame({"ticker": [ticker] * len(prices), "date": dates, "close": prices, "adj_close": prices, "price": prices})


class TestMomentumAndLowVol(unittest.TestCase):
    def test_momentum_computed_when_enough_history(self):
        # Flat 1.0 for a year, then double for the "12mo ago" price, halve
        # for "1mo ago" -> a known, checkable momentum value.
        prices = [1.0] * MOMENTUM_MIN_ROWS
        prices[-MOMENTUM_MIN_ROWS] = 100.0  # 12mo-ago price (index -253)
        prices[-22] = 150.0  # 1mo-ago price
        panel = _price_panel("AAA", prices)

        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)

        self.assertIn("AAA", momentum)
        self.assertAlmostEqual(momentum["AAA"], (150.0 / 100.0) - 1)
        self.assertNotIn("AAA", momentum_skipped)

    def test_momentum_skipped_when_insufficient_history(self):
        panel = _price_panel("BBB", [1.0] * (MOMENTUM_MIN_ROWS - 1))
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)
        self.assertNotIn("BBB", momentum)
        self.assertIn("BBB", momentum_skipped)

    def test_lowvol_skipped_independently_of_momentum(self):
        # Enough history for low-vol (61 rows) but not momentum (253+).
        panel = _price_panel("CCC", [1.0] * LOWVOL_MIN_ROWS)
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)
        self.assertIn("CCC", momentum_skipped)
        self.assertNotIn("CCC", lowvol_skipped)
        self.assertIn("CCC", lowvol)

    def test_lowvol_higher_raw_means_lower_volatility(self):
        # Ticker A: constant price (zero vol). Ticker B: alternates
        # wildly (high vol). A's raw low-vol score should be HIGHER
        # (less negative) than B's, since -0 > -large_std.
        flat_prices = [100.0] * LOWVOL_MIN_ROWS
        volatile_prices = [100.0, 150.0] * (LOWVOL_MIN_ROWS // 2) + [100.0]

        panel = pd.concat([_price_panel("FLAT", flat_prices), _price_panel("VOL", volatile_prices)])
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)

        self.assertGreater(lowvol["FLAT"], lowvol["VOL"])
        self.assertAlmostEqual(lowvol["FLAT"], 0.0)

    def test_zero_price_at_lookback_anchor_is_skipped_not_a_crash(self):
        prices = [1.0] * MOMENTUM_MIN_ROWS
        prices[-MOMENTUM_MIN_ROWS] = 0.0  # degenerate/bad data
        panel = _price_panel("ZERO", prices)

        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)
        self.assertNotIn("ZERO", momentum)
        self.assertIn("ZERO", momentum_skipped)

    def test_empty_panel_returns_empty_results(self):
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(pd.DataFrame(), AS_OF)
        self.assertEqual(momentum, {})
        self.assertEqual(lowvol, {})

    def test_multiple_tickers_scored_independently(self):
        prices_a = [1.0] * MOMENTUM_MIN_ROWS
        prices_a[-MOMENTUM_MIN_ROWS] = 100.0
        prices_a[-22] = 200.0
        prices_b = [1.0] * (MOMENTUM_MIN_ROWS - 1)  # insufficient

        panel = pd.concat([_price_panel("A", prices_a), _price_panel("B", prices_b)])
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)

        self.assertIn("A", momentum)
        self.assertIn("B", momentum_skipped)
        self.assertNotIn("B", momentum)


class TestPriceDates(unittest.TestCase):
    """Enough rows is not enough: the rows must also be recent and unbroken."""

    def _weekday_panel(self, ticker="AAA", end=AS_OF, drop=()):
        """300 weekdays of prices ending at `end`, minus the rows at the
        positions in `drop` (negative, counted from the newest)."""
        dates = pd.bdate_range(end=end, periods=300)
        dates = dates.delete([len(dates) + i for i in drop])
        return pd.DataFrame({"ticker": ticker, "date": dates, "price": [100.0 + i % 2 for i in range(len(dates))]})

    def test_old_prices_are_skipped_for_both_factors(self):
        panel = self._weekday_panel(end=AS_OF - timedelta(days=30))
        momentum, lowvol, momentum_skipped, lowvol_skipped = compute_momentum_and_lowvol(panel, AS_OF)
        self.assertEqual((momentum, lowvol), ({}, {}))
        self.assertEqual((momentum_skipped, lowvol_skipped), ({"AAA"}, {"AAA"}))

    def test_price_age_limit_is_inclusive(self):
        at_limit = _price_panel("OK", [1.0] * 5, end=AS_OF - timedelta(days=MAX_PRICE_AGE_DAYS))
        past_limit = _price_panel("OLD", [1.0] * 5, end=AS_OF - timedelta(days=MAX_PRICE_AGE_DAYS + 1))
        self.assertEqual(find_stale_tickers(pd.concat([at_limit, past_limit]), AS_OF), {"OLD"})

    def test_freshness_is_judged_against_the_scored_date_not_today(self):
        # A backtest scoring a past date must accept prices current back then.
        past = date(2022, 3, 1)
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(self._weekday_panel(end=past), past)
        self.assertIn("AAA", momentum)
        self.assertIn("AAA", lowvol)

    def test_rows_without_a_price_do_not_count_as_fresh(self):
        panel = self._weekday_panel()
        panel.loc[panel.index[-20:], "price"] = None
        self.assertEqual(find_stale_tickers(panel, AS_OF), {"AAA"})

    def test_a_few_missing_sessions_are_tolerated(self):
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(self._weekday_panel(drop=range(-15, -10)), AS_OF)
        self.assertIn("AAA", momentum)
        self.assertIn("AAA", lowvol)

    def test_recent_gap_skips_lowvol_but_not_momentum(self):
        # 12 lost sessions are a fifth of the low-vol window but only a
        # twentieth of the momentum window.
        momentum, lowvol, _, lowvol_skipped = compute_momentum_and_lowvol(self._weekday_panel(drop=range(-25, -13)), AS_OF)
        self.assertIn("AAA", momentum)
        self.assertNotIn("AAA", lowvol)
        self.assertIn("AAA", lowvol_skipped)

    def test_older_gap_skips_momentum_but_not_lowvol(self):
        momentum, lowvol, momentum_skipped, _ = compute_momentum_and_lowvol(self._weekday_panel(drop=range(-150, -130)), AS_OF)
        self.assertNotIn("AAA", momentum)
        self.assertIn("AAA", momentum_skipped)
        self.assertIn("AAA", lowvol)


if __name__ == "__main__":
    unittest.main()
