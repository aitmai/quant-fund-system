"""
US equity market calendar: which daily bars should exist, and since when.

Price ingestion and scoring both need this. "Today" is not a safe answer
for either: the crons run around the clock on UTC runners, so today's bar
may not exist yet, may still be trading, or may never come (a holiday).

Covers NYSE full-day closures. Early closes (1pm ET) need no special
handling, since a session only counts once SETTLED_AFTER has passed.
"""

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import FrozenSet, List, Optional
from zoneinfo import ZoneInfo

MARKET_TZ = ZoneInfo("America/New_York")

# Two hours after the regular close, so providers have published the final
# bar rather than a last-trade snapshot.
SETTLED_AFTER = time(18, 0)

# Closures no rule can predict. Add to this when one is announced.
SPECIAL_CLOSURES = frozenset({
    date(2025, 1, 9),  # National Day of Mourning for President Carter
})

# Sessions a ticker may lack before it counts as lost data. Trading halts
# and closures missing from SPECIAL_CLOSURES are real one- or two-day gaps
# that no refetch can fill.
GAP_ALLOWANCE = 2


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in _holidays(day.year) and day not in SPECIAL_CLOSURES


def trading_days(start: date, end: date) -> List[date]:
    """Every session from start to end, inclusive, oldest first."""
    days = (start + timedelta(days=i) for i in range((end - start).days + 1))
    return [day for day in days if is_trading_day(day)]


def sessions_ending(end: date, count: int) -> List[date]:
    """The last `count` sessions on or before `end`, oldest first."""
    sessions = []
    day = end
    while len(sessions) < count:
        if is_trading_day(day):
            sessions.append(day)
        day -= timedelta(days=1)
    return sessions[::-1]


def last_completed_session(now: Optional[datetime] = None) -> date:
    """The most recent session whose closing prices are final.

    `now` must be timezone-aware; defaults to the current time.
    """
    local = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    day = local.date() if local.time() >= SETTLED_AFTER else local.date() - timedelta(days=1)
    return sessions_ending(day, 1)[0]


@lru_cache(maxsize=None)
def _holidays(year: int) -> FrozenSet[date]:
    memorial_day = date(year, 5, 31)
    memorial_day -= timedelta(days=memorial_day.weekday())
    holidays = {
        _nth_weekday(year, 1, 0, 3),               # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),               # Washington's Birthday
        _easter(year) - timedelta(days=2),         # Good Friday
        memorial_day,
        _observed(date(year, 7, 4)),               # Independence Day
        _nth_weekday(year, 9, 0, 1),               # Labor Day
        _nth_weekday(year, 11, 3, 4),              # Thanksgiving
        _observed(date(year, 12, 25)),             # Christmas
    }
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))  # Juneteenth
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:  # NYSE stays open on Dec 31 when Jan 1 is a Saturday
        holidays.add(_observed(new_year))
    return frozenset(holidays)


def _observed(day: date) -> date:
    """Saturday holidays move to Friday, Sunday holidays to Monday."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous/Meeus algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)
