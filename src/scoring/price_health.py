"""
Price-history check that runs before factor scoring.

Momentum needs MOMENTUM_MIN_ROWS prices inside its lookback window. When
sessions go missing it does not fail: each ticker quietly drops out as
"insufficient history" and the job still reports success. This turns that
into a failed run, so scores built on broken prices are never written.
"""

import os
from dataclasses import dataclass
from datetime import date
from typing import Optional

from ..market_calendar import GAP_ALLOWANCE, last_completed_session, sessions_ending
from .momentum_lowvol import MOMENTUM_MIN_ROWS

# Share of active tickers that must have a complete history. Below 1.0
# because a few names are always mid-backfill or recently delisted.
MIN_COMPLETE_SHARE = float(os.environ.get("PRICE_HEALTH_MIN_COMPLETE_SHARE", "0.95"))

# The daily request budget does not cover the whole universe, so some
# tickers are always a session or two behind. That is late, not lost.
FRESHNESS_ALLOWANCE = 2


class IncompletePriceHistoryError(Exception):
    """Too many active tickers are missing sessions to score safely."""


@dataclass(frozen=True)
class PriceHealth:
    total: int
    complete: int
    checked_through: date

    @property
    def complete_share(self) -> float:
        return self.complete / self.total if self.total else 1.0

    def __str__(self) -> str:
        return (
            f"{self.complete}/{self.total} active tickers have complete price history "
            f"through {self.checked_through}"
        )


def check_price_history(conn, score_date: Optional[date] = None) -> PriceHealth:
    """Raises IncompletePriceHistoryError if coverage is below MIN_COMPLETE_SHARE."""
    health = measure_price_history(conn, score_date)
    if health.complete_share < MIN_COMPLETE_SHARE:
        raise IncompletePriceHistoryError(
            f"Not scoring: {health}, below the required {MIN_COMPLETE_SHARE:.0%}. "
            f"Check the price ingestion job."
        )
    return health


def measure_price_history(conn, score_date: Optional[date] = None) -> PriceHealth:
    latest = last_completed_session()
    if score_date is not None:
        latest = min(latest, score_date)
    checked_through = sessions_ending(latest, FRESHNESS_ALLOWANCE + 1)[0]
    window = sessions_ending(checked_through, MOMENTUM_MIN_ROWS)

    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT u.ticker, MIN(p.date), COUNT(*) FILTER (WHERE p.date = ANY(%s))
                FROM universe u
                LEFT JOIN price_history p ON p.ticker = u.ticker AND p.close IS NOT NULL
                WHERE u.is_active = TRUE
                GROUP BY u.ticker
                """,
                (window,),
            )
            rows = cur.fetchall()

    complete = sum(_is_complete(first_date, stored, window) for _, first_date, stored in rows)
    return PriceHealth(total=len(rows), complete=complete, checked_through=checked_through)


def _is_complete(first_date: Optional[date], stored: int, window) -> bool:
    if first_date is None:
        return False
    # A recent listing is only expected to have bars since it began trading.
    expected = sum(session >= first_date for session in window)
    return expected - stored <= GAP_ALLOWANCE
