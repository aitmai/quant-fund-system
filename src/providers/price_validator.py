"""Market-data integrity validation for price history ingestion.

Enforces financial invariants on daily OHLCV bars before ingestion:
1. Rejects silent partial history (tracks discarded malformed rows).
2. Distinguishes legitimately empty ranges from catastrophic all-malformed responses.
3. Enforces strictly positive, finite prices (no zeros, negatives, NaN, or inf).
4. Enforces strict mathematical OHLC invariants (High >= Low, High >= Open/Close, Low <= Open/Close).
5. Enforces non-negative volume.
6. Enforces date uniqueness (no duplicate daily bars) and chronological ordering.

Raises PriceDataIntegrityError (retryable=True) on failure so provider_factory's
existing circuit breaker can automatically route to the fallback provider.
"""

from dataclasses import dataclass, field
from datetime import date
import math
from typing import List, Optional, Set

from .price_provider_base import PriceBar, PriceDataIntegrityError


@dataclass
class ValidationDiagnostic:
    """Structured audit diagnostic capturing validation details for a ticker."""
    ticker: str
    provider_name: str
    total_raw_rows: int
    valid_bars: int
    malformed_rows_dropped: int
    violations: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.malformed_rows_dropped == 0 and len(self.violations) == 0


def _is_finite_positive(val: Optional[float]) -> bool:
    """True if val is a finite number strictly greater than zero."""
    if val is None:
        return False
    try:
        return math.isfinite(val) and val > 0.0
    except (TypeError, ValueError):
        return False


def validate_price_history(
    bars: List[PriceBar],
    ticker: str,
    start_date: date,
    end_date: Optional[date] = None,
    raw_row_count: int = 0,
    rejected_parse_count: int = 0,
    provider_name: str = "provider",
) -> List[PriceBar]:
    """Validate a batch of PriceBars for a ticker, raising PriceDataIntegrityError on violations.

    Parameters:
        bars: Parsed PriceBar instances.
        ticker: Expected security ticker symbol.
        start_date: Requested query start date.
        end_date: Requested query end date (defaults to today).
        raw_row_count: Total raw observations returned by upstream API.
        rejected_parse_count: Rows dropped due to parsing exceptions.
        provider_name: Name of provider being validated (e.g. 'tiingo', 'yfinance').

    Returns:
        Deduplicated, chronologically sorted List[PriceBar].

    Raises:
        PriceDataIntegrityError: If bars violate financial invariants or if rows were discarded.
    """
    end_date = end_date or date.today()
    violations: List[str] = []

    # 1. Catastrophic all-malformed check:
    # If the provider received raw observations but zero bars survived parsing, this is not
    # an empty date range — it is an upstream format/parsing failure.
    if raw_row_count > 0 and len(bars) == 0:
        diag = ValidationDiagnostic(
            ticker=ticker,
            provider_name=provider_name,
            total_raw_rows=raw_row_count,
            valid_bars=0,
            malformed_rows_dropped=rejected_parse_count,
            violations=["All returned raw rows failed parsing."],
        )
        raise PriceDataIntegrityError(
            f"{provider_name}: received {raw_row_count} raw observations for {ticker} "
            f"but 0 valid bars could be parsed (all rows malformed). Refusing silent empty success.",
            diagnostic=diag,
        )

    # 2. Silent row-loss check:
    # If raw rows were discarded during parsing, returning the remaining bars would create
    # unrecorded historical gaps and advance last_fetched_date without retrying the missing dates.
    if rejected_parse_count > 0:
        diag = ValidationDiagnostic(
            ticker=ticker,
            provider_name=provider_name,
            total_raw_rows=raw_row_count,
            valid_bars=len(bars),
            malformed_rows_dropped=rejected_parse_count,
            violations=[f"Provider discarded {rejected_parse_count} malformed rows during parsing."],
        )
        raise PriceDataIntegrityError(
            f"{provider_name}: discarded {rejected_parse_count} malformed row(s) out of {raw_row_count} "
            f"for {ticker}. Refusing silent partial history; triggering provider fallback.",
            diagnostic=diag,
        )

    # If both raw_row_count and len(bars) are zero, this is a legitimate empty response
    if len(bars) == 0:
        return []

    # 3. Bar-level and series-level invariant verification
    seen_dates: Set[date] = set()
    today = date.today()

    for b in bars:
        b_date = b.date

        # Ticker consistency
        if b.ticker != ticker:
            violations.append(f"Ticker mismatch: bar has '{b.ticker}', expected '{ticker}' on {b_date}")

        # Date validity: must not be in the future
        if b_date > today:
            violations.append(f"Future date: bar date {b_date} is after today {today}")

        # Duplicate date detection
        if b_date in seen_dates:
            violations.append(f"Duplicate date: multiple bars for {b_date}")
        seen_dates.add(b_date)

        # Close price is mandatory for factor calculations and must be finite and > 0
        if not _is_finite_positive(b.close):
            violations.append(f"Invalid close price ({b.close}) on {b_date}: must be finite and > 0")

        # Adjusted close, if provided, must be finite and > 0
        if b.adj_close is not None and not _is_finite_positive(b.adj_close):
            violations.append(f"Invalid adj_close price ({b.adj_close}) on {b_date}: must be finite and > 0")

        # Open price, if provided, must be finite and > 0
        if b.open is not None and not _is_finite_positive(b.open):
            violations.append(f"Invalid open price ({b.open}) on {b_date}: must be finite and > 0")

        # High price, if provided, must be finite and > 0
        if b.high is not None and not _is_finite_positive(b.high):
            violations.append(f"Invalid high price ({b.high}) on {b_date}: must be finite and > 0")

        # Low price, if provided, must be finite and > 0
        if b.low is not None and not _is_finite_positive(b.low):
            violations.append(f"Invalid low price ({b.low}) on {b_date}: must be finite and > 0")

        # Volume, if provided, must be non-negative
        if b.volume is not None:
            if not math.isfinite(b.volume) or b.volume < 0:
                violations.append(f"Invalid volume ({b.volume}) on {b_date}: must be non-negative")

        # 4. Strict OHLC mathematical auction invariants
        # Unadjusted daily auction bars must satisfy: High >= Low, High >= Open/Close, Low <= Open/Close
        if b.high is not None and b.low is not None:
            if b.high < b.low:
                violations.append(f"OHLC inversion: high ({b.high}) < low ({b.low}) on {b_date}")

        if b.high is not None and b.open is not None:
            if b.open > b.high:
                violations.append(f"OHLC violation: open ({b.open}) > high ({b.high}) on {b_date}")

        if b.high is not None and b.close is not None:
            if b.close > b.high:
                violations.append(f"OHLC violation: close ({b.close}) > high ({b.high}) on {b_date}")

        if b.low is not None and b.open is not None:
            if b.open < b.low:
                violations.append(f"OHLC violation: open ({b.open}) < low ({b.low}) on {b_date}")

        if b.low is not None and b.close is not None:
            if b.close < b.low:
                violations.append(f"OHLC violation: close ({b.close}) < low ({b.low}) on {b_date}")

    # If any integrity violations were accumulated, reject the batch
    if violations:
        diag = ValidationDiagnostic(
            ticker=ticker,
            provider_name=provider_name,
            total_raw_rows=raw_row_count,
            valid_bars=len(bars),
            malformed_rows_dropped=rejected_parse_count,
            violations=violations,
        )
        sample_violations = "; ".join(violations[:3])
        if len(violations) > 3:
            sample_violations += f" (and {len(violations) - 3} more)"
        raise PriceDataIntegrityError(
            f"{provider_name}: market data integrity check failed for {ticker} "
            f"({len(violations)} violation(s): {sample_violations}). Triggering provider fallback.",
            diagnostic=diag,
        )

    # Return chronologically sorted bars
    return sorted(bars, key=lambda bar: bar.date)
