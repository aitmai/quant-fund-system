"""
Momentum and low-volatility raw factors (DESIGN.md §3 Stage 2).

Both computed from `price_history` alone, working on the bulk price
panel from data_fetch.fetch_price_panel() — grouped by ticker in memory,
never re-queried per ticker.

Momentum: 12-1 month convention — total return from ~12 months ago to
~1 month ago, deliberately EXCLUDING the most recent month (skips
short-term reversal noise, standard practice). Expressed in TRADING DAYS
(not calendar months) since that's what price_history actually gives us:
~252 trading days ≈ 12 months, ~21 trading days ≈ 1 month.

Low-volatility: inverse of trailing 60-trading-day realized volatility
(std dev of daily returns). Stored as the NEGATIVE of realized vol so a
HIGHER raw value always means "better" for this factor, consistent with
momentum/quality/value's sign convention before z-scoring — z-scoring a
mix of "higher raw = better" and "lower raw = better" columns without
normalizing signs first would silently invert the factor's meaning.

Dates are checked, not just row counts. Counting rows alone would score a
ticker whose prices stopped months ago as if they were current, and would
treat a multi-day jump across missing sessions as a single day's return.
A ticker that fails a check is skipped (NULL), like any other missing data.
"""

from datetime import date
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd

MOMENTUM_LOOKBACK_TRADING_DAYS = 252
MOMENTUM_SKIP_TRADING_DAYS = 21
MOMENTUM_MIN_ROWS = MOMENTUM_LOOKBACK_TRADING_DAYS + 1  # need a price AT the lookback start too

LOWVOL_WINDOW_TRADING_DAYS = 60
LOWVOL_MIN_ROWS = LOWVOL_WINDOW_TRADING_DAYS + 1  # need N+1 prices for N returns

# All three limits are in CALENDAR days, so no holiday calendar is needed.
# A long weekend is 4 days, and ingestion can run a session or two behind
# (its daily budget is smaller than the universe), so 7 allows for both.
MAX_PRICE_AGE_DAYS = 7
# On the 2015-2026 US market calendar, 252 sessions span 364-369 days and
# 60 sessions span 84-91. These limits accept 5 missing sessions in either
# window and reject 15 (momentum) or 10 (low-vol).
MOMENTUM_MAX_SPAN_DAYS = 380
LOWVOL_MAX_SPAN_DAYS = 98


def find_stale_tickers(price_panel: pd.DataFrame, as_of: date) -> Set[str]:
    """Tickers whose latest price is more than MAX_PRICE_AGE_DAYS before
    `as_of` (halted, delisted, or repeatedly failing ingestion)."""
    if price_panel.empty:
        return set()
    last_dates = pd.to_datetime(price_panel.dropna(subset=["price"]).groupby("ticker")["date"].max())
    age_days = (pd.Timestamp(as_of) - last_dates).dt.days
    return set(age_days.index[age_days > MAX_PRICE_AGE_DAYS])


def _has_full_window(dates: np.ndarray, min_rows: int, max_span_days: int) -> bool:
    """True if the last `min_rows` dates exist and sit close enough together
    to really be that many consecutive sessions, give or take a few."""
    if len(dates) < min_rows:
        return False
    return dates[-1] - dates[-min_rows] <= np.timedelta64(max_span_days, "D")


def compute_momentum_and_lowvol(
    price_panel: pd.DataFrame, as_of: date
) -> Tuple[Dict[str, float], Dict[str, float], Set[str], Set[str]]:
    """Returns (momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped).
    The two skip-sets are tracked separately since a ticker can have
    enough history for one but not the other (low-vol needs far less).

    `as_of` is the date being scored. It is required so that a caller can't
    skip the freshness check by accident; for a backtest, pass the
    historical date, not today."""
    momentum_raw: Dict[str, float] = {}
    lowvol_raw: Dict[str, float] = {}
    momentum_skipped: Set[str] = set()
    lowvol_skipped: Set[str] = set()

    if price_panel.empty:
        return momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped

    stale = find_stale_tickers(price_panel, as_of)

    for ticker, group in price_panel.groupby("ticker"):
        if ticker in stale:
            momentum_skipped.add(ticker)
            lowvol_skipped.add(ticker)
            continue

        history = group.dropna(subset=["price"]).sort_values("date")
        prices = history["price"].to_numpy()
        dates = pd.to_datetime(history["date"]).to_numpy()

        if _has_full_window(dates, MOMENTUM_MIN_ROWS, MOMENTUM_MAX_SPAN_DAYS):
            price_1mo_ago = prices[-MOMENTUM_SKIP_TRADING_DAYS - 1]
            price_12mo_ago = prices[-MOMENTUM_LOOKBACK_TRADING_DAYS - 1]
            if price_12mo_ago > 0:
                momentum_raw[ticker] = (price_1mo_ago / price_12mo_ago) - 1
            else:
                momentum_skipped.add(ticker)
        else:
            momentum_skipped.add(ticker)

        if _has_full_window(dates, LOWVOL_MIN_ROWS, LOWVOL_MAX_SPAN_DAYS):
            recent = prices[-LOWVOL_MIN_ROWS:]
            returns = (recent[1:] / recent[:-1]) - 1
            std = returns.std(ddof=1)
            lowvol_raw[ticker] = -float(std)
        else:
            lowvol_skipped.add(ticker)

    return momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped
