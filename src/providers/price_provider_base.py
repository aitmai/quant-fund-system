"""
Price provider interface (DESIGN.md §5 — Data Providers).

Both concrete providers (Tiingo, yfinance) implement this same contract
so ingestion code never branches on which one is active — that decision
lives entirely in provider_factory.py, driven by ingestion_config.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import List, Optional


@dataclass
class PriceBar:
    """One day of prices. Every provider must return the same thing:

    open/high/low/close/volume: AS TRADED that day. Not adjusted for later
        splits or for dividends. Use for market cap and dollar volume.
    adj_close: adjusted for splits AND dividends. Use for returns, never
        for market cap.
    split_ratio: new shares per old share if a split took effect that day
        (10 for 10-for-1, 0.2 for 1-for-5), otherwise None.
    """

    ticker: str
    date: date
    open: Optional[float]
    high: Optional[float]
    low: Optional[float]
    close: Optional[float]
    adj_close: Optional[float]
    volume: Optional[int]
    split_ratio: Optional[float] = None


def share_split_ratio(reported) -> Optional[float]:
    """The exact ratio if `reported` is a real share split, otherwise None.

    Price feeds report spin-offs as "splits" too (GE 2024: 1.253, FedEx
    2026: 1.241), because both move the price. A spin-off leaves the share
    count alone, so it must not be applied to one. Real splits are ratios of
    small whole numbers with 1 to 5 on one side (10:1, 3:2, 1:8). Small
    stock dividends (e.g. 21:20) can't be told apart from spin-offs and
    are left out, and so is a split on the same day as a spin-off, which the
    feeds merge into one number (Honeywell 2026-06-29: 1:2 shown as 0.9535).
    """
    if not reported or not math.isfinite(reported) or reported <= 0:
        return None
    larger = max(reported, 1 / reported)
    nearest = Fraction(larger).limit_denominator(5)
    if nearest == 1 or abs(larger / float(nearest) - 1) > 0.0015:
        return None
    return float(nearest if reported > 1 else 1 / nearest)


class PriceProviderError(Exception):
    """Raised when a provider fails to fetch data.

    `retryable=True` means the failure looks transient (rate limit,
    timeout, 5xx) and worth falling back to the other provider or
    retrying later. `retryable=False` means the failure looks permanent
    for this ticker (404 / delisted / bad symbol) and retrying with a
    different provider is unlikely to help, though we still try once —
    it's cheap and occasionally one provider covers a ticker the other
    doesn't.
    """

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class PricesNotReadyError(PriceProviderError):
    """The prices needed aren't usable yet but should be soon. Nothing is
    wrong with the ticker, so callers keep what is stored and try again
    later without counting a failure."""


class AllProvidersUnavailableError(PriceProviderError):
    """Raised instead of a plain PriceProviderError when EVERY configured
    provider is circuit-broken for the rest of this run — i.e. the
    failure reflects the run's environment (both providers currently
    unusable: rate-limited, or repeatedly returning the "empty
    response"/blocked signature), not anything wrong with THIS specific
    ticker.

    This distinction matters to the caller (price_ingestion.py):
      - A normal PriceProviderError for one ticker is that ticker's own
        problem (bad symbol, genuinely delisted, one-off timeout) and
        should count against its retry_count as usual.
      - AllProvidersUnavailableError means this ticker never really got
        a fair attempt this run — every remaining ticker this run would
        fail identically — so it shouldn't be penalized with a retry
        count it didn't earn, and the run should stop immediately
        rather than burning through MAX_CONSECUTIVE_FAILURES one wasted
        HTTP call at a time.
    """

    def __init__(self, message: str):
        super().__init__(message, retryable=True)


class PriceProvider(ABC):
    name: str = "base"

    @abstractmethod
    def fetch_history(
        self, ticker: str, start_date: date, end_date: Optional[date] = None
    ) -> List[PriceBar]:
        """Return daily OHLCV bars for `ticker` in [start_date, end_date].

        end_date defaults to "today" in the provider implementation.
        Must raise PriceProviderError on failure — never return an empty
        list to signal failure, since an empty list is a valid (if
        unusual) response for a ticker with no bars in range.
        """
        raise NotImplementedError


class FundamentalsRow:
    """Shared output shape for fundamentals providers (FMP, SEC EDGAR).
    Kept here rather than duplicated in each provider module."""

    def __init__(self, ticker, report_date, filed_date, roe, ev_ebitda, fcf_yield, debt_equity, earnings_variance):
        self.ticker = ticker
        self.report_date = report_date
        self.filed_date = filed_date
        self.roe = roe
        self.ev_ebitda = ev_ebitda
        self.fcf_yield = fcf_yield
        self.debt_equity = debt_equity
        self.earnings_variance = earnings_variance
