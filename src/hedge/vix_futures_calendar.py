"""
VIX futures expiration calendar — Phase 9 (Hedge Sleeve), DESIGN.md §3.

CBOE/CFE's free settlement-price CSVs (cdn.cboe.com) are addressed by
exact expiration date, not a month code, so the front-month/next-month
contract's expiration date has to be computed rather than looked up.

Rule (CBOE's published VIX futures expiration convention, confirmed
against a real published contract — see tests): a VIX futures contract
for month M expires on the Wednesday that is 30 days before the third
Friday of month M+1. Verified 2026-07-15 against a real CBOE URL:
VX_2027-01-20.csv is the January 2027 contract, and this formula
reproduces 2027-01-20 exactly. When that Wednesday or that third Friday
is a market holiday, the contract expires on the business day before the
Wednesday instead (e.g. VX_2027-05-18.csv: the third Friday of June 2027
is the Juneteenth holiday).

Pure date math, no I/O — fetching the actual CSV lives in
src/providers/vix_futures_provider.py.
"""

from datetime import date, timedelta
from functools import lru_cache
from typing import Tuple

from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


class USMarketHolidays(AbstractHolidayCalendar):
    """Scheduled full-day US market closures. Not the federal calendar:
    Good Friday is a market holiday, Columbus Day and Veterans Day aren't,
    and a Saturday New Year's Day isn't moved to the Friday before."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=None)
def market_holidays(year: int) -> frozenset:
    return frozenset(USMarketHolidays().holidays(f"{year}-01-01", f"{year}-12-31").date)


def _is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in market_holidays(day.year)


def third_friday(year: int, month: int) -> date:
    """The date of the third Friday of the given month/year."""
    first_of_month = date(year, month, 1)
    days_until_friday = (4 - first_of_month.weekday()) % 7  # Friday = weekday 4
    first_friday = first_of_month + timedelta(days=days_until_friday)
    return first_friday + timedelta(weeks=2)


def vix_futures_expiration(contract_year: int, contract_month: int) -> date:
    """Expiration date for the VIX futures contract nominally labeled
    with `contract_month`/`contract_year` (e.g. contract_month=1 for a
    "January" contract). CBOE's rule: 30 days before the FOLLOWING month's
    third Friday, which is always a Wednesday. If either of those two days
    is a market holiday, the contract expires on the trading day before
    that Wednesday."""
    next_year, next_month = _next_contract_month(contract_year, contract_month)
    reference_friday = third_friday(next_year, next_month)
    expiration = reference_friday - timedelta(days=30)
    if _is_trading_day(expiration) and _is_trading_day(reference_friday):
        return expiration
    expiration -= timedelta(days=1)
    while not _is_trading_day(expiration):
        expiration -= timedelta(days=1)
    return expiration


def _next_contract_month(year: int, month: int) -> Tuple[int, int]:
    if month == 12:
        return year + 1, 1
    return year, month + 1


def nearest_unexpired_contracts(as_of: date, count: int) -> list:
    """The `count` nearest not-yet-expired contract expirations as of
    `as_of`, ascending. Shared scanning logic behind both
    front_and_next_month_contracts (count=2) and the roll-aware sizing
    path (count=3, to have a genuine next-month lined up even after
    rolling past the calendar front-month)."""
    year, month = as_of.year, as_of.month
    if month == 1:
        year, month = year - 1, 12
    else:
        month -= 1

    unexpired = []
    while len(unexpired) < count:
        exp = vix_futures_expiration(year, month)
        if exp >= as_of:
            unexpired.append(exp)
        year, month = _next_contract_month(year, month)
    return unexpired


def front_and_next_month_contracts(as_of: date) -> Tuple[date, date]:
    """Returns (front_month_expiration, next_month_expiration) — the two
    nearest not-yet-expired VIX futures contracts as of `as_of`, with no
    roll-window adjustment. Needed for term-structure signal computation
    on its own terms (contango/backwardation is inherently a comparison
    between whatever is calendar-front and calendar-next, independent of
    any roll decision). For the CONTRACT ACTUALLY USED FOR SIZING, see
    effective_sizing_contract, which applies the 5-trading-day roll rule
    on top of this.
    """
    front, nxt = nearest_unexpired_contracts(as_of, count=2)
    return front, nxt


def effective_sizing_contract(as_of: date, roll_window_trading_days: int = 5) -> Tuple[date, bool]:
    """The contract that should actually be used for hedge SIZING today
    (as opposed to term-structure signal computation) — applies
    DESIGN.md's roll rule: "roll to the next month's contract 5 trading
    days before front-month expiry."

    Trading days exclude weekends and market holidays, so the roll isn't a
    day late in a holiday week.

    Returns (contract_expiration, rolled) — `rolled=True` means the
    calendar front-month was inside the roll window and the next-month
    contract was used instead.
    """
    import numpy as np

    front, nxt, next2 = nearest_unexpired_contracts(as_of, count=3)
    holidays = sorted(market_holidays(as_of.year) | market_holidays(front.year))
    trading_days_to_front_expiry = int(np.busday_count(as_of, front, holidays=holidays))

    if trading_days_to_front_expiry <= roll_window_trading_days:
        return nxt, True
    return front, False
