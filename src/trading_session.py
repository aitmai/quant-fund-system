"""
Which trading session the daily pipeline is working on.

Stages 2-5 used to default to date.today(). GitHub's runners are on UTC and
start scheduled jobs late, so an evening run often began after midnight UTC
and stamped its output with the following day. Stage 5 then looked for the
next trading day after THAT date and skipped a session. Asking which session
last closed in New York gives the same answer however late the job starts,
up to the next day's close.

Weekends are skipped but market holidays are not, matching
_next_trading_day() in scripts/run_risk_sizing_cron.py: this repo has no
holiday calendar yet.
"""

from datetime import date, datetime, time, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

MARKET_TIMEZONE = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)


def latest_completed_session(now: Optional[datetime] = None) -> date:
    """The most recent weekday whose 4pm New York close has passed.

    `now` must be timezone-aware; defaults to the current time.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    local = now.astimezone(MARKET_TIMEZONE)
    session = local.date()
    if local.time() < MARKET_CLOSE:
        session -= timedelta(days=1)
    while session.weekday() >= 5:  # 5=Saturday, 6=Sunday
        session -= timedelta(days=1)
    return session
