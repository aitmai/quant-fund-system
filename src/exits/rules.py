"""
Long-sleeve exit rules — DESIGN.md §3 "Exit Rule — Long Sleeve (fix #1)".

Pure logic, no I/O. Reading positions/prices/rankings and writing
exit_signals lives in scripts/run_exit_rules_cron.py.

These only produce signals. Nothing here sells anything: a person reviews
the signal and records the sale with scripts/record_trade.py.

Known gap: DESIGN.md also asks for an exit when the value z-score "has
inverted sharply", but gives no threshold and exit_rules_config has no row
for one. That check is left out until the threshold is decided.
"""

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Optional


@dataclass(frozen=True)
class ExitConfig:
    min_hold_quarters: int
    stop_loss: float  # a fraction, e.g. -0.25
    shortlist_size: int  # ranked below this = would not be picked today


@dataclass(frozen=True)
class Holding:
    ticker: str
    avg_cost_basis: float
    purchase_date: Optional[date]
    price: float


@dataclass(frozen=True)
class Ranking:
    rank: int
    score: float


@dataclass(frozen=True)
class ExitSignal:
    ticker: str
    rule: str
    score: Optional[float]
    rank: Optional[int]
    unrealized_pnl_pct: float  # percent, the unit the GUI prints


def add_months(day: date, months: int) -> date:
    month_index = day.year * 12 + (day.month - 1) + months
    year, month = divmod(month_index, 12)
    last_day = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last_day))


def requalification_date(purchase_date: date, today: date, min_hold_quarters: int) -> Optional[date]:
    """The most recent quarterly check date on or before today, counted from
    purchase. None while the position is still inside its minimum hold."""
    quarters = min_hold_quarters
    if add_months(purchase_date, 3 * quarters) > today:
        return None
    while add_months(purchase_date, 3 * (quarters + 1)) <= today:
        quarters += 1
    return add_months(purchase_date, 3 * quarters)


def requalification_due(holding: Holding, today: date, last_check: Optional[date], config: ExitConfig) -> bool:
    """last_check is the last completed run before today. Comparing against
    it, rather than asking "is today the check date?", means a missed run or
    a weekend delays the quarterly check instead of skipping it."""
    if holding.purchase_date is None:
        return False
    check_date = requalification_date(holding.purchase_date, today, config.min_hold_quarters)
    return check_date is not None and (last_check is None or last_check < check_date)


def evaluate(
    holding: Holding,
    ranking: Optional[Ranking],
    requalify: bool,
    config: ExitConfig,
) -> List[ExitSignal]:
    """Signals for one holding. ranking is None when today's ranking doesn't
    include the ticker, i.e. the pipeline would not pick it today."""
    pnl = holding.price / holding.avg_cost_basis - 1
    triggered = []
    if pnl <= config.stop_loss:
        triggered.append("stop_loss")
    if requalify and (ranking is None or ranking.rank > config.shortlist_size):
        triggered.append("requalification")
    return [
        ExitSignal(
            ticker=holding.ticker,
            rule=rule,
            score=ranking.score if ranking else None,
            rank=ranking.rank if ranking else None,
            unrealized_pnl_pct=pnl * 100,
        )
        for rule in triggered
    ]
