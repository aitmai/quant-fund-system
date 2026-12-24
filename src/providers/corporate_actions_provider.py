"""
Splits and cash dividends from Yahoo Finance (via yfinance).

Separate from YFinanceProvider because the PriceProvider interface is
about price bars, and because these are needed only for the tickers the
fund has traded, not for the whole universe.
"""

import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List

import yfinance as yf

from src.portfolio.corporate_actions import Dividend, Split, dividend_as_paid
from src.providers.price_provider_base import PriceProviderError

REQUEST_TIMEOUT_SECONDS = float(os.environ.get("PRICE_REQUEST_TIMEOUT_SECONDS", "15"))

# Start a little early so a ticker first bought today still returns rows.
# Otherwise "no rows" could not be told apart from a failed request.
LOOKBACK_BUFFER_DAYS = 10


@dataclass(frozen=True)
class ReportedActions:
    splits: List[Split]  # as Yahoo reports them, spinoff ratios included
    dividends: List[Dividend]  # restored to the amount paid at the time


def fetch_reported_actions(ticker: str, since: date) -> ReportedActions:
    """Every split and dividend from shortly before `since` until today.

    Raises PriceProviderError if Yahoo returns nothing. An empty response
    must never be read as "no splits and no dividends".
    """
    try:
        df = yf.Ticker(ticker).history(
            start=(since - timedelta(days=LOOKBACK_BUFFER_DAYS)).isoformat(),
            end=(date.today() + timedelta(days=1)).isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise PriceProviderError(f"yfinance request failed for {ticker}: {exc}", retryable=True)

    if df is None or df.empty or not {"Dividends", "Stock Splits"} <= set(df.columns):
        raise PriceProviderError(f"yfinance returned no split/dividend data for {ticker}", retryable=True)

    splits = [Split(ts.date(), float(r)) for ts, r in df["Stock Splits"].items() if r > 0]
    dividends = [
        # Yahoo's restated amounts carry about 6 decimals, so the product is
        # rounded to drop the noise (GE: 0.0799994 -> 0.08).
        Dividend(ts.date(), round(dividend_as_paid(float(amount), ts.date(), splits), 4))
        for ts, amount in df["Dividends"].items()
        if amount > 0
    ]
    return ReportedActions(splits, dividends)
