"""
Factor report card: does each Stage 2 factor predict anything on its own?

Stage 3 blends the factors, so its accuracy cannot say which of them carry
information. This module scores each one separately. At every month end it
ranks stocks by a signal, ranks them by what happened next, and correlates
the two rankings (the "rank IC"). See docs/factor_report_card.md for the
method, the results and their limits.

Every signal is oriented so that HIGHER means "better" (same convention as
momentum_lowvol.py), and every target so that a POSITIVE IC means the
signal worked.

Pure functions over DataFrames: no database or network access in here.
"""

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from .data_fetch import PRICE_LOOKBACK_DAYS
from .momentum_lowvol import compute_momentum_and_lowvol
from .zscore import sector_zscore

HORIZONS_TRADING_DAYS = (21, 63, 126)
TRADING_DAYS_PER_MONTH = 21

# Published rules of the CryptoAIMeta Stock Signals v0.1 score: one year of
# daily changes, at least 200 of them present, compared across the whole
# market rather than within sector.
YEAR_WINDOW = 252
YEAR_MIN_RETURNS = 200

MIN_STOCKS_PER_MONTH = 30

# Fixed before any result was seen. 3.0 rather than the usual 2.0 because
# many signal/target/horizon combinations are tested at once, so some would
# pass 2.0 by luck (Harvey, Liu & Zhu 2016, "...and the Cross-Section of
# Expected Returns").
SUPPORTED_T = 3.0
WEAK_T = 2.0


def month_ends(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Last trading day of each month in a date-by-ticker price table."""
    days = prices.index.to_series()
    return pd.DatetimeIndex(days.groupby(days.dt.to_period("M")).last())


def price_signals(
    prices: pd.DataFrame,
    sector_map: Dict[str, str],
    joined: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Price-based signals at every month end, indexed by (score_date, ticker).

    momentum_z and lowvol_z come from the production functions, fed only the
    prices known on that date. `joined` (ticker -> index join date) drops
    stocks that were not members yet; an unknown join date is excluded, not
    guessed.
    """
    frames = []
    for as_of in month_ends(prices):
        window = prices.loc[as_of - pd.Timedelta(days=PRICE_LOOKBACK_DAYS):as_of]
        eligible = window.columns[window.iloc[-1].notna()]
        if joined is not None:
            eligible = eligible[(joined.reindex(eligible) <= as_of).to_numpy()]
        if eligible.empty:
            continue
        window = window[eligible]

        panel = window.rename_axis(index="date", columns="ticker").stack().rename("price").reset_index()
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(panel)

        year = window.pct_change(fill_method=None).iloc[-YEAR_WINDOW:]
        year_vol = year.std().where(year.count() >= YEAR_MIN_RETURNS)

        signals = pd.DataFrame(
            {
                "momentum_z": pd.Series(sector_zscore(momentum, sector_map), dtype=float),
                "lowvol_z": pd.Series(sector_zscore(lowvol, sector_map), dtype=float),
                "lowvol_60d": pd.Series(lowvol, dtype=float),
                "lowvol_252d": -year_vol,
            }
        )
        signals.index = pd.MultiIndex.from_product([[as_of], signals.index], names=["score_date", "ticker"])
        frames.append(signals)
    return pd.concat(frames).dropna(how="all") if frames else pd.DataFrame()


def forward_targets(prices: pd.DataFrame, horizon: int) -> Dict[str, pd.DataFrame]:
    """What happened over the next `horizon` trading days, by date and ticker.

    All three start the day AFTER the score date, so nothing a signal has
    already seen can leak in. Windows running past the last price are NaN.
    """
    future_return = prices.shift(-horizon) / prices - 1
    daily = prices.pct_change(fill_method=None)
    future_vol = daily.rolling(horizon).std().shift(-horizon)
    return {
        "return": future_return,
        # Return per unit of risk: the fair test for low volatility, which
        # claims a smoother ride rather than a higher raw return.
        "risk_adjusted": future_return / future_vol.where(future_vol > 0),
        "calmness": -future_vol,
    }


def _per_month(signals: pd.DataFrame, target: pd.DataFrame, statistic: Callable) -> pd.DataFrame:
    """statistic(signal, outcome) for each signal, one row per month. NaN
    where fewer than MIN_STOCKS_PER_MONTH stocks have both values."""
    rows = {}
    for as_of, group in signals.groupby(level="score_date"):
        group = group.droplevel("score_date")
        outcome = target.loc[as_of].reindex(group.index)
        rows[as_of] = {
            name: statistic(group[name][known], outcome[known])
            if (known := group[name].notna() & outcome.notna()).sum() >= MIN_STOCKS_PER_MONTH
            else np.nan
            for name in group.columns
        }
    return pd.DataFrame.from_dict(rows, orient="index", dtype=float)


def _rank_ic(signal: pd.Series, outcome: pd.Series) -> float:
    if signal.nunique() < 2 or outcome.nunique() < 2:
        return np.nan  # everything tied: there is no ranking to test
    return signal.rank().corr(outcome.rank())


def _decile_spread(signal: pd.Series, outcome: pd.Series) -> float:
    rank = signal.rank(pct=True)
    return outcome[rank > 0.9].mean() - outcome[rank <= 0.1].mean()


def monthly_ic(signals: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank IC of each signal against `target`, one row per month."""
    return _per_month(signals, target, _rank_ic)


def monthly_decile_spread(signals: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Mean outcome of each signal's top 10% minus its bottom 10%, per month."""
    return _per_month(signals, target, _decile_spread)


def newey_west_t(series: pd.Series, horizon: int) -> float:
    """t-statistic of the mean, allowing for overlapping outcome windows.

    A 126-day outcome measured monthly shares five months with its
    neighbour, so a plain t-statistic would count the same evidence
    several times over.
    """
    x = series.dropna().to_numpy()
    lags = int(np.ceil(horizon / TRADING_DAYS_PER_MONTH))
    n = len(x)
    if n <= lags + 1:
        return float("nan")
    dev = x - x.mean()
    variance = dev @ dev / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (dev[lag:] @ dev[:-lag]) / n
    return float(x.mean() / np.sqrt(variance / n)) if variance > 0 else float("nan")


def verdict(t_stat: float, first_half: float, second_half: float) -> str:
    """Turn the numbers into one word, by rules fixed in advance.

    "supported" also needs the same sign in both halves of the sample, so
    one lucky stretch of history is not enough.
    """
    if not np.isfinite(t_stat):
        return "not enough data"
    if t_stat <= -WEAK_T:
        return "backwards"
    if t_stat >= SUPPORTED_T and first_half > 0 and second_half > 0:
        return "supported"
    if t_stat >= WEAK_T:
        return "weak"
    return "not supported"


def build_report(signals: pd.DataFrame, prices: pd.DataFrame, horizons=HORIZONS_TRADING_DAYS) -> pd.DataFrame:
    """One row per target, signal and horizon. See the module docstring."""
    rows = []
    for horizon in horizons:
        targets = forward_targets(prices, horizon)
        spreads = monthly_decile_spread(signals, targets["return"])
        for target_name, target in targets.items():
            ics = monthly_ic(signals, target)
            for name in signals.columns:
                ic = ics[name].dropna()
                half = len(ic) // 2
                first, second = ic.iloc[:half].mean(), ic.iloc[half:].mean()
                t_stat = newey_west_t(ic, horizon)
                rows.append(
                    {
                        "target": target_name,
                        "signal": name,
                        "horizon": horizon,
                        "months": len(ic),
                        "mean_ic": ic.mean(),
                        "t_stat": t_stat,
                        "ic_1st_half": first,
                        "ic_2nd_half": second,
                        "decile_spread_pct": spreads[name].mean() * 100 if target_name == "return" else np.nan,
                        "verdict": verdict(t_stat, first, second),
                    }
                )
    return pd.DataFrame(rows).sort_values(["target", "signal", "horizon"], ignore_index=True)


def compare_signals(signals: pd.DataFrame, prices: pd.DataFrame, a: str, b: str, horizons=HORIZONS_TRADING_DAYS) -> pd.DataFrame:
    """Is signal `a` better than `b`? Tests the month-by-month IC gap on the
    same stocks, which is far sharper than comparing two separate averages."""
    both = signals[[a, b]].dropna()
    rows = []
    for horizon in horizons:
        for target_name, target in forward_targets(prices, horizon).items():
            ics = monthly_ic(both, target)
            gap = ics[a] - ics[b]
            rows.append({"target": target_name, "horizon": horizon, "ic_gap": gap.mean(), "t_stat": newey_west_t(gap, horizon)})
    return pd.DataFrame(rows).sort_values(["target", "horizon"], ignore_index=True)
