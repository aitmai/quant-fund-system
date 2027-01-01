"""
Realized volatility + GARCH(1,1) forward-vol forecast — Phase 9 (Hedge
Sleeve), DESIGN.md §3: "Implied vs. realized volatility spread" and
"GARCH(1,1) forward volatility forecast" are two of the three inputs to
the continuous hedge-sizing signal (the third, VIX term structure,
lives in vix_futures_provider.py).

API verified live 2026-07-15 against the real `arch==7.0.0` package on
synthetic data (this library needs no network access, unlike every
other Phase 9 data source, so it was tested directly rather than
assumed): arch_model(..., mean='Zero', vol='Garch', p=1, q=1).fit() then
.forecast(horizon=h, reindex=False).variance.values[-1, k-1] gives the
forecasted variance for the day k steps ahead (k = 1..h), in the same
units as the input returns.

Two forecasts are offered, and they answer different questions:
  - garch_forecast_annualized(): the volatility of ONE day, `horizon`
    steps ahead (tomorrow, by default).
  - garch_forecast_over_horizon_annualized(): the AVERAGE volatility
    over the next N trading days. This is the one the hedge job stores,
    because it is the only one comparable with an option's implied vol.

Units: DESIGN.md's vol_hedge_state.implied_vol comes from options data
as an ANNUALIZED DECIMAL (e.g. 0.1476 — confirmed live from the SPY
options chain in options_provider.py). realized_vol and garch_forecast
must be in the SAME units to be comparable (that comparison IS the
"implied vs realized spread" signal) — so every volatility function
here returns an annualized decimal, not raw daily std or percent.

This is deliberately NOT the same convention as
src/scoring/momentum_lowvol.py's lowvol factor, which stores raw
(un-annualized, negated) daily-return std — that's fine there because
it's only ever used for cross-sectional RANKING among stocks, never
compared against an absolute externally-sourced number like options IV.
"""

from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365
MIN_OBSERVATIONS_FOR_GARCH = 100  # arch's own fit reliably needs a real history, not a few dozen points


def daily_returns_pct(prices: pd.Series) -> pd.Series:
    """Simple daily returns as PERCENT (e.g. 1.2, not 0.012) — the scale
    `arch_model` is documented to work best with numerically (very small
    decimal returns can cause optimizer convergence issues). Drops the
    leading NaN from pct_change()."""
    return (prices.pct_change(fill_method=None) * 100.0).dropna()


def realized_volatility_annualized(returns_pct: pd.Series, window: int = 21) -> Optional[float]:
    """Trailing `window`-day realized volatility (std of daily % returns),
    annualized to a decimal (e.g. 0.18) to match options-implied vol's
    units. Default window of 21 trading days (~1 month) mirrors the
    "~21 trading days ≈ 1 month" convention already used in
    momentum_lowvol.py. Returns None if there isn't enough history for
    even one full window — never a fabricated number from a partial one."""
    if len(returns_pct) < window:
        return None
    trailing = returns_pct.tail(window)
    daily_std_pct = trailing.std(ddof=1)
    if pd.isna(daily_std_pct):
        return None
    return float((daily_std_pct / 100.0) * np.sqrt(TRADING_DAYS_PER_YEAR))


def calendar_days_to_trading_days(calendar_days: int) -> Optional[int]:
    """Approximate number of trading days in `calendar_days` calendar
    days (x 252/365, rounded, never below 1). Options are quoted in
    calendar days to expiration; GARCH steps are trading days, because
    the model is fitted on one return per trading day. A 30-45 DTE put
    spans roughly 21-31 trading days.

    Returns None for a negative or missing input: an already-expired
    contract has no remaining life to forecast over, and turning that
    into "1 day" would be inventing a horizon. (0 is valid — expiration
    day itself still has one session left — and maps to 1.)

    Deliberately an approximation, not a holiday-calendar count: this
    repo has no trading-calendar dependency (see the same note in
    scripts/run_risk_sizing_cron.py), and being off by one day out of
    ~25 moves an averaged variance forecast by well under its own
    estimation error."""
    if calendar_days is None or calendar_days < 0:
        return None
    return max(1, round(calendar_days * TRADING_DAYS_PER_YEAR / CALENDAR_DAYS_PER_YEAR))


def _garch_variance_path_pct_sq(returns_pct: pd.Series, horizon: int) -> Optional[np.ndarray]:
    """Fits GARCH(1,1) (zero-mean, normal innovations — the standard
    baseline spec) and returns the forecast DAILY variance for each of
    the next `horizon` trading days, in percent-squared: element k-1 is
    the variance forecast for day t+k.

    Returns None (never raises, never a fabricated number) when:
    - horizon is not a positive whole number (None, a float, a bool
      or anything below 1) — checked here because arch itself raises on
      these instead of returning
    - there isn't enough history to fit reliably (< MIN_OBSERVATIONS_FOR_GARCH)
    - the optimizer fails to converge (res.convergence_flag != 0) —
      confirmed live that this attribute is exactly how the real arch
      library reports fit failure, not an exception
    - any forecast variance in the path is NaN or negative
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        return None
    if len(returns_pct) < MIN_OBSERVATIONS_FOR_GARCH:
        return None

    from arch import arch_model

    try:
        model = arch_model(returns_pct, mean="Zero", vol="Garch", p=1, q=1, dist="normal")
        result = model.fit(disp="off")
    except Exception:
        return None

    if result.convergence_flag != 0:
        return None

    forecast = result.forecast(horizon=int(horizon), reindex=False)
    path = np.asarray(forecast.variance.values[-1, :horizon], dtype=float)
    if len(path) != horizon or np.isnan(path).any() or (path < 0).any():
        return None
    return path


def _annualize_daily_variance_pct_sq(variance_pct_sq: float) -> float:
    return float((np.sqrt(variance_pct_sq) / 100.0) * np.sqrt(TRADING_DAYS_PER_YEAR))


def garch_forecast_annualized(returns_pct: pd.Series, horizon: int = 1) -> Optional[float]:
    """Fits a GARCH(1,1) model on `returns_pct` and returns the forecast
    volatility of the SINGLE day `horizon` steps ahead, annualized to a
    decimal. With the default horizon=1 that is tomorrow's volatility.

    This is a one-day number. It is NOT comparable to an option's
    implied vol, which prices the average variance over the option's
    whole remaining life — use garch_forecast_over_horizon_annualized()
    for that comparison.

    Returns None under the conditions listed on
    _garch_variance_path_pct_sq()."""
    path = _garch_variance_path_pct_sq(returns_pct, horizon)
    if path is None:
        return None
    return _annualize_daily_variance_pct_sq(path[-1])


def garch_forecast_over_horizon_annualized(returns_pct: pd.Series, horizon_days: int) -> Optional[float]:
    """GARCH(1,1) forecast of the volatility expected ON AVERAGE over the
    next `horizon_days` trading days, annualized to a decimal:

        sqrt( mean(var[t+1], ..., var[t+horizon_days]) ) x sqrt(252)

    This is the GARCH number that is like-for-like with an option's
    implied vol. Implied vol is the market's price for the total
    variance between now and expiration, quoted as an annualized
    average — so the model-side counterpart has to average the forecast
    over the same span. Variances are averaged (not vols) because
    variance is what adds up across days.

    Why this matters: GARCH forecasts mean-revert. After a quiet spell
    tomorrow's forecast sits BELOW the long-run level and the following
    weeks drift back up; after a shock it sits ABOVE and decays. Read
    against implied vol, the one-day forecast therefore makes a 30-45
    day option look MORE EXPENSIVE than it is in calm markets (forecast
    too low, so implied minus forecast is too wide) and CHEAPER than it
    is in stressed markets (forecast too high) — the two regimes in
    which a hedge-sizing signal gets used.

    In practice the change is mostly a shift upward, not a symmetric
    correction: on SPY 2019-2026 the one-day forecast was below this
    one on about 80% of days (volatility spends most of its time below
    its long-run level), by about one vol point on an ordinary day. See
    scripts/study_garch_horizon.py.

    Pass horizon_days in TRADING days — convert an option's calendar
    days to expiration with calendar_days_to_trading_days().

    Returns None under the conditions listed on
    _garch_variance_path_pct_sq()."""
    path = _garch_variance_path_pct_sq(returns_pct, horizon_days)
    if path is None:
        return None
    return _annualize_daily_variance_pct_sq(float(path.mean()))
