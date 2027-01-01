"""
yfinance price provider.

Free, no API key. Wraps Yahoo Finance's unofficial endpoint via the
`yfinance` package (already a pinned dependency for the hedge sleeve's
live options pricing — see DESIGN.md §5). No published rate limit, but
aggressive bulk pulls can get soft-blocked (HTTP 429-equivalent errors
surfaced by yfinance as empty frames or exceptions), so this treats
"empty result with no obvious reason" as retryable rather than a hard
failure, since it's frequently transient throttling rather than a real
missing ticker.
"""

import math
import os
from datetime import date, timedelta
from typing import List, Optional

import yfinance as yf

from .price_provider_base import (
    PriceBar,
    PriceProvider,
    PriceProviderError,
    PricesNotReadyError,
    share_split_ratio,
)

# Explicit, not relying on yfinance's own default (which has varied across
# versions and isn't guaranteed for the pinned 0.2.40). Without this, a
# single stalled connection to Yahoo can hang the request indefinitely,
# stalling the whole daily-price-ingestion run behind one bad ticker.
# Matches the same pattern already used in tiingo_provider.py.
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("PRICE_REQUEST_TIMEOUT_SECONDS", "15"))
# See _is_worth_checking().
RECENT_EVENT_DAYS = 7


class YFinanceProvider(PriceProvider):
    name = "yfinance"

    def fetch_history(
        self, ticker: str, start_date: date, end_date: Optional[date] = None
    ) -> List[PriceBar]:
        end_date = end_date or date.today()
        # Always fetch up to today: Yahoo's prices are adjusted for every split
        # so far, so undoing that needs the splits after end_date as well.
        # yfinance's `end` is exclusive of the given date in practice for daily
        # bars, so pad by one day to make end_date inclusive like Tiingo's API.
        fetch_end = max(end_date, date.today()) + timedelta(days=1)

        try:
            df = yf.Ticker(ticker).history(
                start=start_date.isoformat(),
                end=fetch_end.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True,  # adds the "Stock Splits" column; prices are the same either way
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            # Covers requests.exceptions.Timeout/ConnectionError as well as
            # yfinance's own wrapped exceptions — all treated as retryable,
            # since a timeout says nothing about whether the ticker is valid.
            raise PriceProviderError(f"yfinance request failed for {ticker}: {exc}", retryable=True)

        if df is None or df.empty:
            # Could be a genuinely delisted/bad ticker, or Yahoo throttling us.
            # Treat as retryable — the fallback provider (Tiingo) will tell us
            # definitively via its own 404 if the ticker really doesn't exist.
            raise PriceProviderError(
                f"yfinance returned no rows for {ticker} (delisted, bad symbol, or throttled)",
                retryable=True,
            )

        if "Stock Splits" not in df.columns:
            raise PriceProviderError(f"yfinance returned no split data for {ticker}", retryable=True)

        # Even with auto_adjust=False, Yahoo's prices and volume are already
        # split-adjusted (that flag only controls dividends). Walk back from
        # the newest row, collecting the events that happened after each day.
        # Yahoo adjusts for spin-offs in the same way, so those are undone too,
        # though they are not reported as a split_ratio.
        bars = []
        factor = 1.0
        next_close = unchecked_event = None
        for idx, row in reversed(list(df.iterrows())):
            try:
                close = _number(row["Close"])
                if unchecked_event and close and next_close:
                    _check_event_is_applied(ticker, close / next_close, unchecked_event)
                    unchecked_event = None
                volume = _number(row["Volume"])
                bar = PriceBar(
                    ticker=ticker,
                    date=idx.date(),
                    open=_scaled(row["Open"], factor),
                    high=_scaled(row["High"], factor),
                    low=_scaled(row["Low"], factor),
                    close=_scaled(close, factor),
                    adj_close=_number(row["Adj Close"]),
                    volume=round(volume / factor) if volume is not None else None,
                    split_ratio=share_split_ratio(row["Stock Splits"]),
                )
                event = _number(row["Stock Splits"])
            except (KeyError, ValueError, TypeError):
                continue
            # With actions=True, a dividend or split listed before the day's
            # first trade comes as a row with no prices.
            if bar.date <= end_date and (close is not None or bar.split_ratio):
                bars.append(bar)
            if event:
                if not (close or next_close):
                    raise PricesNotReadyError(
                        f"yfinance lists a {event:g} split for {ticker} on {bar.date} but has no price since then yet"
                    )
                if _is_worth_checking(event, bar.date):
                    unchecked_event = event
                factor *= bar.split_ratio or event
            next_close = close or next_close

        return bars[::-1]

    def estimate_response_bandwidth_mb(self, num_bars: int) -> float:
        """yfinance has no published bandwidth cap (unlike FMP), so this
        exists only for symmetry with TiingoProvider / dashboard totals."""
        return (num_bars * 150) / (1024 * 1024)


def _number(value) -> Optional[float]:
    return float(value) if value is not None and value == value else None


def _scaled(value, factor: float) -> Optional[float]:
    value = _number(value)
    # Rounded only to drop floating-point noise (40.5 * 10 / 10).
    return round(value * factor, 6) if value is not None else None


def _is_worth_checking(ratio: float, event_date: date) -> bool:
    """A split of 2:1 or more is unmistakable in the prices. A smaller one can
    look like an ordinary bad day, so it is only doubted while it is new.
    Doubting it forever would block the ticker for good."""
    is_recent = date.today() - event_date <= timedelta(days=RECENT_EVENT_DAYS)
    return is_recent or max(ratio, 1 / ratio) >= 1.99


def _check_event_is_applied(ticker: str, price_step: float, ratio: float):
    """Yahoo may list a split before adjusting the older prices. Undoing an
    adjustment that isn't there would be wrong by the full ratio, so wait.

    `price_step` is the last close before the event / the first one after:
    near 1 if the older prices are adjusted, near `ratio` if not."""
    if abs(math.log(price_step)) > abs(math.log(price_step / ratio)):
        raise PricesNotReadyError(
            f"yfinance lists a {ratio:g} split for {ticker} but its prices don't reflect it yet"
        )
