"""
Point-in-time portfolio state, rebuilt from `trades` — DESIGN.md §6.5.

`positions` only describes the portfolio as it is now. A snapshot for an
earlier date must not use it: the fund may have bought or sold since. The
functions here answer "what did the fund hold, and how much cash did it
have, at the close of this date?" from the trade ledger, which is never
edited and so always has the answer.

Used by scripts/compute_portfolio_snapshot.py. Every function takes a
cursor, so the caller owns the transaction.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class Trade:
    ticker: str
    sleeve: str
    side: str
    quantity: Decimal
    dollar_amount: Decimal


@dataclass(frozen=True)
class Holding:
    quantity: Decimal
    # Dollars per unit at the most recent trade. Taken from dollar_amount
    # rather than price so that any contract multiplier recorded in the
    # ledger carries through to the valuation.
    last_trade_value: Decimal


def replay_holdings(trades: Iterable[Trade]) -> Dict[Tuple[str, str], Holding]:
    """Open holdings after applying `trades` in order, keyed by (ticker, sleeve).

    Raises ValueError if more is sold than was held. The fund can't be
    short, so that means a trade is missing or misdated, and any NAV
    built on it would be wrong.
    """
    holdings: Dict[Tuple[str, str], Holding] = {}
    for trade in trades:
        key = (trade.ticker, trade.sleeve)
        held = holdings[key].quantity if key in holdings else Decimal(0)
        quantity = held + trade.quantity if trade.side == "buy" else held - trade.quantity
        if quantity < 0:
            raise ValueError(
                f"trades sell {trade.quantity} {trade.ticker} ({trade.sleeve}) when only {held} "
                f"were held — check for a missing or misdated trade"
            )
        if quantity == 0:
            holdings.pop(key, None)
        else:
            holdings[key] = Holding(quantity, trade.dollar_amount / trade.quantity)
    return holdings


def is_historical(cur, snapshot_date: date) -> bool:
    """True if the portfolio has moved on since `snapshot_date`, meaning a
    later trade or a later snapshot exists. `positions` can't be used for
    such a date, and must not be re-marked to its older prices."""
    cur.execute(
        """
        SELECT EXISTS (SELECT 1 FROM trades WHERE trade_date > %s)
            OR EXISTS (SELECT 1 FROM portfolio_snapshots WHERE snapshot_date > %s)
        """,
        (snapshot_date, snapshot_date),
    )
    return cur.fetchone()[0]


def cash_balance(cur, initial_capital, as_of: date) -> float:
    """Initial capital plus the cash effect of every trade up to `as_of`."""
    cur.execute(
        """
        SELECT COALESCE(SUM(
            CASE WHEN side = 'buy' THEN -(dollar_amount + commission_fees)
                 ELSE (dollar_amount - commission_fees)
            END
        ), 0)
        FROM trades
        WHERE trade_date <= %s
        """,
        (as_of,),
    )
    return float(initial_capital) + float(cur.fetchone()[0])


def _fetch_trades(cur, as_of: date) -> List[Trade]:
    # trades has a date but no time, so same-day trades are ordered by when
    # they were recorded.
    cur.execute(
        """
        SELECT t.ticker, t.sleeve, t.side, t.quantity, t.dollar_amount
        FROM trades t
        LEFT JOIN job_runs j ON j.run_id = t.run_id
        WHERE t.trade_date <= %s
        ORDER BY t.trade_date, j.start_time, t.trade_id
        """,
        (as_of,),
    )
    return [Trade(*row) for row in cur.fetchall()]


def _fetch_closes(cur, tickers: List[str], as_of: date) -> Dict[str, Decimal]:
    """Latest close on or before `as_of` for each ticker that has one."""
    cur.execute(
        """
        SELECT DISTINCT ON (ticker) ticker, close
        FROM price_history
        WHERE ticker = ANY(%s) AND date <= %s AND close IS NOT NULL
        ORDER BY ticker, date DESC
        """,
        (tickers, as_of),
    )
    return dict(cur.fetchall())


def sleeve_values(cur, as_of: date, job) -> Dict[str, float]:
    """Market value of the long and hedge sleeves at the close of `as_of`.

    Same valuation rules as a current-day snapshot: the long sleeve uses
    the latest close, and the hedge sleeve, which has no daily marks yet,
    uses its last trade. A long holding with no close also falls back to
    its last trade, with a note on the job.
    """
    holdings = replay_holdings(_fetch_trades(cur, as_of))
    long_tickers = sorted(ticker for ticker, sleeve in holdings if sleeve == "long")
    closes = _fetch_closes(cur, long_tickers, as_of) if long_tickers else {}

    values = {"long": Decimal(0), "hedge": Decimal(0)}
    for (ticker, sleeve), holding in holdings.items():
        unit_value = holding.last_trade_value
        if sleeve == "long":
            if ticker in closes:
                unit_value = closes[ticker]
            else:
                job.note(f"no price_history for {ticker} on/before {as_of}, used last trade price {unit_value}")
        values[sleeve] += holding.quantity * unit_value
    return {sleeve: float(value) for sleeve, value in values.items()}


def refresh_next_daily_return(cur, snapshot_date: date, total_nav: float) -> None:
    """Re-derive the following snapshot's daily figures from this NAV.

    They were measured against whatever snapshot came before it at the
    time. Adding or correcting an earlier one changes that baseline. Only
    the next row depends on it, and cumulative return never does.
    """
    cur.execute(
        """
        UPDATE portfolio_snapshots
        SET daily_pnl = total_nav - %s,
            daily_return_pct = (total_nav - %s) / NULLIF(%s, 0) * 100
        WHERE snapshot_date = (
            SELECT MIN(snapshot_date) FROM portfolio_snapshots WHERE snapshot_date > %s
        )
        """,
        (total_nav, total_nav, total_nav, snapshot_date),
    )
