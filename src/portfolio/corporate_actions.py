"""
Splits and cash dividends on held shares.

A split changes how many shares are held without a trade, and a dividend
pays cash without a trade. Neither shows up in the `trades` ledger, so
anything derived only from trades is wrong after either one.

Everything here is a pure function of the ledger plus a list of actions,
with no database or network access. Share counts are recomputed from the
first trade each time instead of being multiplied in place, so running
twice, or running late, gives the same answer.

Dates are ex-dates: the first day the stock trades on the new terms.
Trades dated on a split's ex-date are taken to be in new shares.
"""

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Iterable, Optional

# Every ordinary split of a current S&P 500 stock since 2015 is n:1, 1:n,
# 3:2 or 5:4. Yahoo also reports spinoffs as "splits", with ratios such as
# 1.281 (GE / GE HealthCare), which only describe a price adjustment. No
# extra shares of the parent are received, so those must not be applied.
MAX_SPLIT_DENOMINATOR = 4


@dataclass(frozen=True)
class Trade:
    trade_date: date
    side: str  # "buy" | "sell"
    quantity: float
    price: float


@dataclass(frozen=True)
class Split:
    ex_date: date
    ratio: float  # new shares per old share: 10.0 for 10:1, 0.125 for 1:8


@dataclass(frozen=True)
class Dividend:
    ex_date: date
    cash_per_share: float


@dataclass(frozen=True)
class Holding:
    quantity: float
    avg_cost: float
    opened: Optional[date]  # first buy since the position was last empty


class LedgerError(ValueError):
    """The ledger sells more shares than it can account for."""


def is_ordinary_split(ratio: float) -> bool:
    """True for ratios that are safe to apply without a person checking."""
    if ratio <= 0 or ratio == 1:
        return False
    fraction = Fraction(ratio).limit_denominator(1000)
    if abs(float(fraction) - ratio) > 1e-6:
        return False
    return fraction.denominator <= MAX_SPLIT_DENOMINATOR or fraction.numerator == 1


def split_factor(splits: Iterable[Split], after: date, through: date) -> float:
    """Combined ratio of the splits with after < ex_date <= through."""
    factor = 1.0
    for split in splits:
        if after < split.ex_date <= through:
            factor *= split.ratio
    return factor


def dividend_as_paid(reported: float, ex_date: date, reported_splits: Iterable[Split]) -> float:
    """Undo Yahoo's restatement of old dividends.

    Yahoo divides past dividends by every later "split", spinoffs
    included, so pass all reported ratios here and not only ordinary ones.
    """
    return reported * split_factor(reported_splits, after=ex_date, through=date.max)


def replay(trades: Iterable[Trade], splits: Iterable[Split], as_of: date) -> Holding:
    """Shares held and average cost at the end of `as_of`."""
    # On one day: split first, then buys, then sells.
    events = [(s.ex_date, 0, s) for s in splits if s.ex_date <= as_of]
    events += [(t.trade_date, 1 if t.side == "buy" else 2, t) for t in trades if t.trade_date <= as_of]
    events.sort(key=lambda e: e[:2])

    quantity = avg_cost = 0.0
    opened = None
    for day, _, event in events:
        if isinstance(event, Split):
            quantity *= event.ratio
            avg_cost /= event.ratio
        elif event.side == "buy":
            opened = opened or day
            total = quantity * avg_cost + event.quantity * event.price
            quantity += event.quantity
            avg_cost = total / quantity
        else:
            if event.quantity > quantity + 1e-6:
                raise LedgerError(f"sold {event.quantity:g} on {day} but only {quantity:g} held")
            quantity -= event.quantity
            if quantity < 1e-6:
                quantity = avg_cost = 0.0
                opened = None
    return Holding(quantity, avg_cost, opened)


def dividend_cash(
    trades: Iterable[Trade], splits: Iterable[Split], dividends: Iterable[Dividend], as_of: date
) -> float:
    """Cash earned from dividends with an ex-date on or before `as_of`.

    Only shares held before the ex-date earn the dividend: a buy on the
    ex-date does not, and a sell on the ex-date still does.
    """
    trades, splits = list(trades), list(splits)
    total = 0.0
    for dividend in dividends:
        if dividend.ex_date > as_of:
            continue
        earlier = [t for t in trades if t.trade_date < dividend.ex_date]
        total += replay(earlier, splits, dividend.ex_date).quantity * dividend.cash_per_share
    return total


def marked_quantity(quantity: float, splits: Iterable[Split], price_date: date) -> float:
    """Shares to multiply by a close dated `price_date`.

    Daily ingestion stores each close as quoted that day, so a close from
    before a split is per OLD share. That matters on the split day itself,
    until the first new close arrives, and when a past date is valued.
    Pricing today's share count with it would overstate a 10:1 split
    tenfold, so the count is put back on the price's own terms.
    """
    return quantity / split_factor(splits, after=price_date, through=date.max)
