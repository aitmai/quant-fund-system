"""Read one consistent, exchange-dated input window for scoring or simulation."""
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from src.backtest import InputError
from src.scoring.point_in_time import WINDOW_MONTHS


def closed_session(requested=None, *, now=None):
    """No machine-local dates. Only an implicit request may roll back over a holiday."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    today = now.tz_convert("America/New_York").date()
    day = requested or today
    if day > today:
        raise InputError("The last session has not closed yet.")
    if day.year < 1971:
        raise InputError("Choose a valid exchange session.")
    exchange = xcals.get_calendar("XNYS", start=day - timedelta(days=16), end=day + timedelta(days=3))
    last = exchange.date_to_session(day, direction="previous")
    if requested and last.date() != day:
        raise InputError("Choose a valid exchange session.")
    if exchange.session_close(last) > now:
        if requested:
            raise InputError("The last session has not closed yet.")
        last = exchange.previous_session(last)
    return last.date()


@dataclass
class Market:
    bars: pd.DataFrame
    filings: pd.DataFrame
    calendar: pd.DatetimeIndex
    offset: int
    sectors: dict
    quality: dict


def load_market(cur, start: date, end: date, *, price_only=False, backtest=False):
    """Caller owns a REPEATABLE READ transaction and uses a RealDictCursor."""
    if start.year < 1971 or end > pd.Timestamp.now(tz="UTC").date():
        raise InputError("Use dates inside local history and allow one earlier session for the signal.")
    # Include the previous signals, complete training months, and a full
    # momentum warmup. No lookup of max(date) beyond the requested cutoff.
    first = (pd.Timestamp(start).replace(day=1) - pd.DateOffset(months=WINDOW_MONTHS + 1)
             - pd.Timedelta(days=400)).date()
    exchange = xcals.get_calendar("XNYS", start=first - timedelta(days=14), end=end + timedelta(days=7))
    cal = exchange.sessions_in_range(first, end)
    offset = int(cal.searchsorted(pd.Timestamp(start)))
    if offset == len(cal):
        raise InputError("No trading sessions in this range.")
    if exchange.session_close(cal[-1]) > pd.Timestamp.now(tz="UTC"):
        raise InputError("The last session has not closed yet.")
    cur.execute("SELECT ticker, sector FROM universe WHERE is_active ORDER BY ticker")
    sectors = {r["ticker"]: r["sector"] for r in cur.fetchall()}
    cur.execute("""
        SELECT p.ticker, u.sector, p.date AS day, p.open, p.high, p.low, p.close, p.volume,
               COALESCE(p.adj_close, p.close) AS adjusted
        FROM price_history p JOIN universe u USING (ticker)
        WHERE u.is_active AND p.date BETWEEN %s AND %s ORDER BY p.date, p.ticker
    """, (first, cal[-1].date()))
    records = cur.fetchall()
    # PostgreSQL NUMERIC supports NaN. Distinguish it from a genuine SQL NULL
    # before pandas converts missing quotes to floating-point NaN.
    if any(row[key] is not None and not isfinite(row[key])
           for row in records for key in ("open", "high", "low", "close", "adjusted")):
        raise InputError("Invalid or duplicate price bars. Repair local market data before retrying.")
    bars = pd.DataFrame(records)
    if bars.empty:
        raise InputError("No price history. Run price ingestion first.")
    bars["day"] = pd.to_datetime(bars.day)
    off_calendar = ~bars.day.isin(cal)
    bars = bars.loc[~off_calendar].copy()
    if bars.empty or bars.day.max() != cal[-1]:
        raise InputError("Missing prices for the requested session. Refresh local data first.")
    if backtest and bars.day.min() >= cal[offset]:
        raise InputError("Use dates inside local history and allow one earlier session for the signal.")
    # Keep Decimal execution prices. A missing open must not cancel a close
    # order, or vice versa. Treat malformed facts as errors, not zero prices.
    px = bars[["open", "high", "low", "close", "adjusted"]].astype(float)
    volume = bars.volume.astype(float)
    if (bars.duplicated(["day", "ticker"]).any()
            or (px <= 0).any().any() or (volume < 0).any()
            or (px.low > px.high).any() or (px.low > px[["open", "close"]].min(axis=1)).any()
            or (px.high < px[["open", "close"]].max(axis=1)).any()):
        raise InputError("Invalid or duplicate price bars. Repair local market data before retrying.")
    bars.loc[px.close.isna() | volume.eq(0), "adjusted"] = np.nan
    bars.loc[volume.eq(0), ["open", "close"]] = None
    if not bars.loc[bars.day == cal[-1], "adjusted"].notna().any():
        raise InputError("Missing prices for the requested session. Refresh local data first.")
    filings = pd.DataFrame()
    invalid_filings = 0
    if not price_only:
        cur.execute("""
            SELECT ticker, report_date AS period, filed_date AS filed,
                   roe, ev_ebitda, fcf_yield, debt_equity, earnings_variance
            FROM fundamentals JOIN universe USING (ticker)
            WHERE is_active AND filed_date < %s ORDER BY filed_date, report_date, ticker
        """, (cal[-1].date(),))
        filings = pd.DataFrame(cur.fetchall())
        if not filings.empty:
            valid = filings.filed > filings.period
            invalid_filings = int((~valid & (filings.filed >= first)).sum())
            filings = filings.loc[valid].copy()
            for key in ("filed", "period"):
                filings[key] = pd.to_datetime(filings[key])
            for key in ("roe", "ev_ebitda", "fcf_yield", "debt_equity", "earnings_variance"):
                filings[key] = filings[key].astype(float).replace([np.inf, -np.inf], np.nan)
            # Net losses divided by negative equity look profitable. Neither
            # equity-based ratio can be compared to positive-equity peers.
            filings.loc[filings.debt_equity < 0, ["roe", "debt_equity"]] = np.nan
    recent = bars[bars.day >= cal[offset]]
    # Sessions before a ticker's first observed bar are not internal data gaps.
    # This diagnostic is computed after loading and never used for scoring.
    leading = sum(max(0, int(cal.searchsorted(day)) - offset) for day in bars.groupby("ticker").day.min())
    quality = dict(off_calendar=int(off_calendar.sum()), invalid_filings=invalid_filings,
                   before_first=leading,
                   missing_closes=len(sectors) * (len(cal) - offset) - int(recent.adjusted.count()) - leading,
                   missing_volume=int(recent.volume.isna().sum()), sessions=len(cal) - offset)
    return Market(bars, filings, cal, offset, sectors, quality)
