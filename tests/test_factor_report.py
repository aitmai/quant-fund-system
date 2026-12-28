import unittest

import numpy as np
import pandas as pd

from src.scoring import factor_report as fr
from src.scoring.momentum_lowvol import compute_momentum_and_lowvol


def _random_prices(n_days=700, n_stocks=60, seed=0, daily_vol=0.01) -> pd.DataFrame:
    """Random walks: past prices say nothing about future returns."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 1, (n_days, n_stocks)) * daily_vol
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), index=dates, columns=[f"T{i:02d}" for i in range(n_stocks)])


def _sectors(prices) -> dict:
    return {t: f"S{i % 3}" for i, t in enumerate(prices.columns)}


class TestPriceSignals(unittest.TestCase):
    def test_changing_the_future_never_changes_a_past_signal(self):
        prices = _random_prices()
        cutoff = fr.month_ends(prices)[20]
        tampered = prices.copy()
        tampered.loc[tampered.index > cutoff] *= np.linspace(1, 9, prices.shape[1])

        before = fr.price_signals(prices, _sectors(prices)).loc[:cutoff]
        after = fr.price_signals(tampered, _sectors(prices)).loc[:cutoff]
        self.assertGreater(len(before), 0)
        pd.testing.assert_frame_equal(before, after)

    def test_60_day_signal_is_the_production_calculation(self):
        prices = _random_prices()
        as_of = fr.month_ends(prices)[-1]
        panel = prices.reset_index(names="date").melt("date", var_name="ticker", value_name="price")
        _, lowvol, _, _ = compute_momentum_and_lowvol(panel)

        got = fr.price_signals(prices, _sectors(prices)).loc[as_of, "lowvol_60d"]
        for ticker, expected in lowvol.items():
            self.assertAlmostEqual(got[ticker], expected)

    def test_252_day_signal_needs_200_returns(self):
        prices = _random_prices()
        prices.iloc[:-200, 0] = np.nan  # 200 prices -> 199 returns
        prices.iloc[:-201, 1] = np.nan  # 201 prices -> 200 returns
        last = fr.price_signals(prices, _sectors(prices)).loc[fr.month_ends(prices)[-1], "lowvol_252d"]
        self.assertTrue(np.isnan(last["T00"]))
        self.assertAlmostEqual(last["T01"], -prices["T01"].pct_change(fill_method=None).std())

    def test_stock_is_excluded_before_it_joined_or_when_join_date_is_unknown(self):
        prices = _random_prices()
        ends = fr.month_ends(prices)
        joined = pd.Series(pd.Timestamp("2000-01-01"), index=prices.columns)
        joined["T00"] = ends[20]
        joined["T01"] = pd.NaT
        signals = fr.price_signals(prices, _sectors(prices), joined)

        self.assertNotIn("T00", signals.loc[ends[19]].index)
        self.assertIn("T00", signals.loc[ends[20]].index)
        self.assertNotIn("T01", signals.index.get_level_values("ticker"))

    def test_stock_that_stopped_trading_is_excluded(self):
        prices = _random_prices()
        prices.iloc[-5:, 0] = np.nan
        signals = fr.price_signals(prices, _sectors(prices))
        self.assertNotIn("T00", signals.loc[fr.month_ends(prices)[-1]].index)


class TestForwardTargets(unittest.TestCase):
    def test_uses_only_days_after_the_score_date(self):
        prices = pd.DataFrame({"A": [100.0, 110.0, 99.0, 108.9]}, index=pd.bdate_range("2024-01-01", periods=4))
        targets = fr.forward_targets(prices, 2)
        self.assertAlmostEqual(targets["return"]["A"].iloc[0], -0.01)
        expected_vol = np.std([0.10, -0.10], ddof=1)
        self.assertAlmostEqual(targets["calmness"]["A"].iloc[0], -expected_vol)
        self.assertAlmostEqual(targets["risk_adjusted"]["A"].iloc[0], -0.01 / expected_vol)

    def test_unfinished_window_is_missing_not_guessed(self):
        prices = _random_prices(n_days=50)
        for target in fr.forward_targets(prices, 21).values():
            self.assertTrue(target.iloc[-21:].isna().all().all())
            self.assertTrue(target.iloc[-22].notna().all())

    def test_frozen_price_has_no_risk_adjusted_return(self):
        prices = pd.DataFrame({"A": [5.0] * 30}, index=pd.bdate_range("2024-01-01", periods=30))
        self.assertTrue(fr.forward_targets(prices, 21)["risk_adjusted"]["A"].isna().all())


class TestIcAndSpread(unittest.TestCase):
    def _one_month(self, signal, outcome):
        day = pd.Timestamp("2024-01-31")
        tickers = [f"T{i}" for i in range(len(signal))]
        index = pd.MultiIndex.from_product([[day], tickers], names=["score_date", "ticker"])
        return pd.DataFrame({"s": signal}, index=index, dtype=float), pd.DataFrame([outcome], index=[day], columns=tickers, dtype=float)

    def test_perfect_and_inverted_rankings(self):
        x = np.arange(40)
        self.assertAlmostEqual(fr.monthly_ic(*self._one_month(x, np.exp(x / 10)))["s"].iloc[0], 1.0)
        self.assertAlmostEqual(fr.monthly_ic(*self._one_month(x, -x))["s"].iloc[0], -1.0)

    def test_too_few_stocks_or_no_variation_gives_no_answer(self):
        few = np.arange(fr.MIN_STOCKS_PER_MONTH - 1)
        self.assertTrue(np.isnan(fr.monthly_ic(*self._one_month(few, few))["s"].iloc[0]))
        self.assertTrue(np.isnan(fr.monthly_ic(*self._one_month(np.ones(40), np.arange(40)))["s"].iloc[0]))

    def test_missing_outcomes_are_dropped_not_filled(self):
        outcome = np.arange(40, dtype=float)
        outcome[:5] = np.nan
        self.assertAlmostEqual(fr.monthly_ic(*self._one_month(np.arange(40), outcome))["s"].iloc[0], 1.0)

    def test_decile_spread_is_top_tenth_minus_bottom_tenth(self):
        spread = fr.monthly_decile_spread(*self._one_month(np.arange(40), np.arange(40)))
        self.assertAlmostEqual(spread["s"].iloc[0], np.mean([36, 37, 38, 39]) - np.mean([0, 1, 2, 3]))


class TestNeweyWest(unittest.TestCase):
    def test_matches_hand_calculation(self):
        # mean 2.5, deviations -1.5 -.5 .5 1.5, one lag at half weight:
        # variance = 5/4 + 2 * 0.5 * 1.25/4 = 1.5625
        t = fr.newey_west_t(pd.Series([1.0, 2.0, 3.0, 4.0]), 21)
        self.assertAlmostEqual(t, 2.5 / np.sqrt(1.5625 / 4))

    def test_overlapping_windows_do_not_inflate_confidence(self):
        noise = pd.Series(np.random.default_rng(1).normal(0.1, 1, 400))
        overlapping = noise.rolling(6).mean().dropna()
        naive = overlapping.mean() / (overlapping.std() / np.sqrt(len(overlapping)))
        self.assertLess(abs(fr.newey_west_t(overlapping, 126)), 0.6 * abs(naive))

    def test_too_short_is_not_a_number(self):
        self.assertTrue(np.isnan(fr.newey_west_t(pd.Series([0.1, 0.2]), 21)))


class TestVerdict(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(fr.verdict(3.0, 0.01, 0.01), "supported")
        self.assertEqual(fr.verdict(5.0, 0.09, -0.01), "weak")  # one good half is not enough
        self.assertEqual(fr.verdict(2.5, 0.01, 0.01), "weak")
        self.assertEqual(fr.verdict(1.9, 0.01, 0.01), "not supported")
        self.assertEqual(fr.verdict(-2.0, -0.01, -0.01), "backwards")
        self.assertEqual(fr.verdict(float("nan"), 0.0, 0.0), "not enough data")


class TestReportEndToEnd(unittest.TestCase):
    def test_finds_persistent_volatility_but_no_return_skill_in_random_walks(self):
        # Every stock has its own fixed volatility and no drift, so calm
        # stocks stay calm (true signal) and nothing predicts risk-adjusted
        # return (no signal). The report must tell the two apart.
        prices = _random_prices(n_days=1500, daily_vol=np.linspace(0.005, 0.03, 60))
        signals = fr.price_signals(prices, _sectors(prices))
        report = fr.build_report(signals, prices, horizons=(21,)).set_index(["target", "signal"])

        for signal in ("lowvol_60d", "lowvol_252d", "lowvol_z"):
            self.assertEqual(report.loc[("calmness", signal), "verdict"], "supported")
            self.assertNotEqual(report.loc[("risk_adjusted", signal), "verdict"], "supported")

    def test_longer_window_wins_when_volatility_never_changes(self):
        prices = _random_prices(n_days=1500, daily_vol=np.linspace(0.010, 0.014, 60))
        signals = fr.price_signals(prices, _sectors(prices))
        gap = fr.compare_signals(signals, prices, "lowvol_252d", "lowvol_60d", horizons=(21,)).set_index("target")
        self.assertGreater(gap.loc["calmness", "ic_gap"], 0)
        self.assertGreater(gap.loc["calmness", "t_stat"], fr.SUPPORTED_T)


if __name__ == "__main__":
    unittest.main()
