import unittest

import numpy as np
import pandas as pd

from src.hedge.volatility import (
    MIN_OBSERVATIONS_FOR_GARCH,
    TRADING_DAYS_PER_YEAR,
    calendar_days_to_trading_days,
    daily_returns_pct,
    garch_forecast_annualized,
    garch_forecast_over_horizon_annualized,
    realized_volatility_annualized,
)


class TestDailyReturnsPct(unittest.TestCase):
    def test_computes_pct_returns_not_decimal(self):
        prices = pd.Series([100.0, 101.0, 99.99])
        returns = daily_returns_pct(prices)
        self.assertAlmostEqual(returns.iloc[0], 1.0)  # 1% up, expressed as 1.0 not 0.01
        self.assertEqual(len(returns), 2)  # leading NaN dropped


class TestRealizedVolatilityAnnualized(unittest.TestCase):
    def test_known_constant_volatility_annualizes_correctly(self):
        # Constant daily return magnitude alternating sign gives a known,
        # computable std, so the annualization math itself is checkable.
        np.random.seed(0)
        returns_pct = pd.Series(np.random.normal(0, 1.0, 60))  # ~1% daily std
        vol = realized_volatility_annualized(returns_pct, window=21)
        self.assertIsNotNone(vol)
        # 1% daily std annualized ~= 0.01 * sqrt(252) ~= 0.1587
        self.assertAlmostEqual(vol, 0.16, delta=0.05)

    def test_insufficient_history_returns_none(self):
        returns_pct = pd.Series([0.5, -0.3, 0.2])  # far fewer than window=21
        self.assertIsNone(realized_volatility_annualized(returns_pct, window=21))

    def test_uses_only_trailing_window_not_full_history(self):
        # A long flat-then-volatile series: realized vol should reflect
        # only the recent volatile tail, not be diluted by the flat past.
        flat = pd.Series(np.zeros(100))
        volatile = pd.Series(np.random.RandomState(1).normal(0, 3.0, 21))
        combined = pd.concat([flat, volatile], ignore_index=True)
        vol = realized_volatility_annualized(combined, window=21)
        self.assertGreater(vol, 0.2)  # clearly reflects the volatile tail, not near-zero


class TestGarchForecastAnnualized(unittest.TestCase):
    def test_insufficient_history_returns_none_without_fitting(self):
        short_series = pd.Series(np.random.normal(0, 1.0, MIN_OBSERVATIONS_FOR_GARCH - 1))
        self.assertIsNone(garch_forecast_annualized(short_series))

    def test_fits_and_forecasts_on_real_arch_library(self):
        # No mocking here — this runs the actual arch package, since it's
        # a pure computational library needing no network access, unlike
        # every other Phase 9 data source. Verified live before writing
        # volatility.py; this test guards against a future arch upgrade
        # silently changing the API shape this module depends on.
        #
        # IMPORTANT: uses a genuinely SIMULATED GARCH(1,1) process, not
        # plain i.i.d. normal noise. Pure noise has no real volatility
        # clustering, so the optimizer lands on a degenerate boundary
        # solution (alpha=0.0000, confirmed) — which converged on Linux
        # but failed to converge on Windows with a real ConvergenceWarning
        # ("Inequality constraints incompatible"), a genuine cross-
        # platform/scipy-version flakiness caught during real testing.
        # Simulating actual GARCH structure converges to a proper
        # interior solution reliably (confirmed: fits recover parameters
        # close to the true simulated omega/alpha/beta).
        rng = np.random.RandomState(42)
        n = 750
        omega, alpha, beta = 0.05, 0.10, 0.85
        sigma2 = np.zeros(n)
        returns = np.zeros(n)
        sigma2[0] = omega / (1 - alpha - beta)
        for t in range(1, n):
            sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
            returns[t] = rng.normal(0, np.sqrt(sigma2[t]))
        returns_pct = pd.Series(returns)

        vol = garch_forecast_annualized(returns_pct, horizon=1)

        self.assertIsNotNone(vol)
        self.assertGreater(vol, 0.0)
        # Sanity range — not a tight bound, just guards against a
        # units/scaling bug (e.g. forgetting to annualize, or
        # double-annualizing).
        self.assertLess(vol, 1.0)

    def test_all_nan_series_returns_none_not_exception(self):
        nan_series = pd.Series([float("nan")] * (MIN_OBSERVATIONS_FOR_GARCH + 10))
        self.assertIsNone(garch_forecast_annualized(nan_series))


def _simulated_garch_returns(final_shock_pct=None, seed=42, n=750):
    """A genuinely simulated GARCH(1,1) series (see the note in
    TestGarchForecastAnnualized on why plain noise is not usable here),
    with long-run daily variance omega / (1 - alpha - beta) = 1.0, i.e.
    ~1% a day. `final_shock_pct` overwrites the last return, to put the
    model in a known state: a large value means "the day after a
    shock", 0.0 means "the day after a dead-quiet session"."""
    rng = np.random.RandomState(seed)
    omega, alpha, beta = 0.05, 0.10, 0.85
    sigma2 = np.zeros(n)
    returns = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
        returns[t] = rng.normal(0, np.sqrt(sigma2[t]))
    if final_shock_pct is not None:
        returns[-1] = final_shock_pct
    return pd.Series(returns)


class TestCalendarDaysToTradingDays(unittest.TestCase):
    def test_hedge_put_dte_window_maps_to_about_one_trading_month(self):
        # DESIGN.md's put is 30-45 calendar DTE.
        self.assertEqual(calendar_days_to_trading_days(30), 21)
        self.assertEqual(calendar_days_to_trading_days(45), 31)

    def test_full_year_round_trips(self):
        self.assertEqual(calendar_days_to_trading_days(365), TRADING_DAYS_PER_YEAR)

    def test_never_below_one_day(self):
        # A put on its last calendar day still has one session of
        # variance left; 0 would make the forecast undefined.
        self.assertEqual(calendar_days_to_trading_days(1), 1)
        self.assertEqual(calendar_days_to_trading_days(0), 1)

    def test_negative_or_missing_days_return_none_not_a_made_up_horizon(self):
        # An already-expired contract has no remaining life; flooring it
        # to "1 day" would invent a horizon.
        self.assertIsNone(calendar_days_to_trading_days(-1))
        self.assertIsNone(calendar_days_to_trading_days(-30))
        self.assertIsNone(calendar_days_to_trading_days(None))


class TestGarchForecastOverHorizonAnnualized(unittest.TestCase):
    HORIZON = 21  # ~30 calendar DTE

    def _single_day_vols(self, returns_pct, horizon):
        return [garch_forecast_annualized(returns_pct, horizon=k) for k in range(1, horizon + 1)]

    def test_one_day_horizon_equals_the_existing_one_day_forecast(self):
        returns_pct = _simulated_garch_returns()
        self.assertAlmostEqual(
            garch_forecast_over_horizon_annualized(returns_pct, horizon_days=1),
            garch_forecast_annualized(returns_pct, horizon=1),
            places=10,
        )

    def test_is_root_mean_of_the_daily_variance_forecasts(self):
        # The definition itself: average the per-day VARIANCES over the
        # horizon, then take the root. Averaging the vols instead would
        # understate it (Jensen), so this pins the right one.
        returns_pct = _simulated_garch_returns(final_shock_pct=6.0)
        daily_vols = np.array(self._single_day_vols(returns_pct, self.HORIZON))
        expected = float(np.sqrt(np.mean(daily_vols ** 2)))

        actual = garch_forecast_over_horizon_annualized(returns_pct, horizon_days=self.HORIZON)

        self.assertAlmostEqual(actual, expected, places=10)
        self.assertGreater(actual, float(np.mean(daily_vols)))

    def test_after_a_shock_one_day_forecast_overstates_the_horizon(self):
        # The day after a 6% move (vs. ~1% normal), tomorrow's forecast
        # is far above the long-run level and decays from there — so the
        # average over the option's life is lower than the 1-day number.
        returns_pct = _simulated_garch_returns(final_shock_pct=6.0)
        one_day = garch_forecast_annualized(returns_pct, horizon=1)
        over_horizon = garch_forecast_over_horizon_annualized(returns_pct, horizon_days=self.HORIZON)
        far_ahead = garch_forecast_annualized(returns_pct, horizon=250)

        self.assertGreater(one_day, over_horizon)
        self.assertGreater(over_horizon, far_ahead)
        # Not a rounding difference: several vol points.
        self.assertGreater(one_day - over_horizon, 0.02)

    def test_after_a_quiet_spell_one_day_forecast_understates_the_horizon(self):
        # Mirror case: a run of dead-flat sessions pulls tomorrow's
        # forecast below the long-run level, and it drifts back up.
        returns = _simulated_garch_returns().to_numpy().copy()
        returns[-15:] = 0.0
        returns_pct = pd.Series(returns)
        one_day = garch_forecast_annualized(returns_pct, horizon=1)
        over_horizon = garch_forecast_over_horizon_annualized(returns_pct, horizon_days=self.HORIZON)
        far_ahead = garch_forecast_annualized(returns_pct, horizon=250)

        self.assertLess(one_day, over_horizon)
        self.assertLess(over_horizon, far_ahead)

    def test_daily_variance_path_matches_the_garch_recursion(self):
        # Independent check of the slice taken from arch's forecast
        # object: rebuild the variance path by hand from the fitted
        # parameters with the textbook GARCH(1,1) recursion —
        #   var[t+1] = omega + alpha * r[t]^2 + beta * var[t]
        #   var[t+k] = omega + (alpha + beta) * var[t+k-1]
        # — and require the function's answer to equal the root mean of
        # THAT path. The other tests build their expectation from the
        # module's own single-day function, so only this one would catch
        # reading the wrong row/column of the forecast.
        from arch import arch_model

        returns_pct = _simulated_garch_returns(final_shock_pct=6.0)
        fit = arch_model(returns_pct, mean="Zero", vol="Garch", p=1, q=1, dist="normal").fit(disp="off")
        omega, alpha, beta = fit.params["omega"], fit.params["alpha[1]"], fit.params["beta[1]"]
        last_return = returns_pct.iloc[-1]
        last_variance = fit.conditional_volatility.iloc[-1] ** 2

        path = [omega + alpha * last_return ** 2 + beta * last_variance]
        for _ in range(self.HORIZON - 1):
            path.append(omega + (alpha + beta) * path[-1])
        expected = float(np.sqrt(np.mean(path)) / 100.0 * np.sqrt(TRADING_DAYS_PER_YEAR))

        actual = garch_forecast_over_horizon_annualized(returns_pct, horizon_days=self.HORIZON)

        self.assertAlmostEqual(actual, expected, places=8)

    def test_longer_horizons_move_steadily_toward_the_long_run_level(self):
        # After a shock the averaged forecast should fall as the horizon
        # lengthens and flatten out near the model's long-run volatility
        # (simulated at 1% a day, i.e. 0.01 * sqrt(252) ~= 0.159).
        returns_pct = _simulated_garch_returns(final_shock_pct=6.0)
        vols = [
            garch_forecast_over_horizon_annualized(returns_pct, horizon_days=h)
            for h in (1, 5, 21, 63, 252, 2000)
        ]
        for shorter, longer in zip(vols, vols[1:]):
            self.assertGreater(shorter, longer)
        # Loose bound on the level: the fit recovers the simulated
        # parameters only approximately from 750 points.
        self.assertAlmostEqual(vols[-1], 0.01 * np.sqrt(TRADING_DAYS_PER_YEAR), delta=0.03)

    def test_insufficient_history_returns_none(self):
        short_series = pd.Series(np.random.normal(0, 1.0, MIN_OBSERVATIONS_FOR_GARCH - 1))
        self.assertIsNone(garch_forecast_over_horizon_annualized(short_series, horizon_days=self.HORIZON))

    def test_non_positive_horizon_returns_none(self):
        returns_pct = _simulated_garch_returns()
        self.assertIsNone(garch_forecast_over_horizon_annualized(returns_pct, horizon_days=0))
        self.assertIsNone(garch_forecast_over_horizon_annualized(returns_pct, horizon_days=-5))

    def test_non_integer_horizon_returns_none_not_an_exception(self):
        # arch itself raises on these; this module's contract is "None,
        # never raises". None is what calendar_days_to_trading_days()
        # hands back for an expired contract, so it must pass through.
        returns_pct = _simulated_garch_returns()
        for bad in (None, 21.0, 2.5, float("nan"), True):
            with self.subTest(horizon_days=bad):
                self.assertIsNone(garch_forecast_over_horizon_annualized(returns_pct, horizon_days=bad))
                self.assertIsNone(garch_forecast_annualized(returns_pct, horizon=bad))

    def test_numpy_integer_horizon_is_accepted(self):
        returns_pct = _simulated_garch_returns()
        self.assertAlmostEqual(
            garch_forecast_over_horizon_annualized(returns_pct, horizon_days=np.int64(self.HORIZON)),
            garch_forecast_over_horizon_annualized(returns_pct, horizon_days=self.HORIZON),
            places=12,
        )

    def test_all_nan_series_returns_none_not_exception(self):
        nan_series = pd.Series([float("nan")] * (MIN_OBSERVATIONS_FOR_GARCH + 10))
        self.assertIsNone(garch_forecast_over_horizon_annualized(nan_series, horizon_days=self.HORIZON))


if __name__ == "__main__":
    unittest.main()
