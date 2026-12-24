"""
Database access for splits and dividends on the long sleeve.

`trades` and `corporate_actions` are the only inputs. Share counts and
dividend cash are always recomputed from them, never kept as a running
balance, for the same reason compute_portfolio_snapshot.py replays the
ledger for cash: the result can be rebuilt at any time and can't drift.
"""

import json
from collections import defaultdict
from datetime import date
from typing import Dict, List, Tuple

from src.portfolio.corporate_actions import (
    Dividend, Holding, Split, Trade, dividend_cash, is_ordinary_split,
)

# Events that change the share itself. If a person has already entered one
# of these for a day, their row wins over what Yahoo reports for that day.
STOCK_EVENT_TYPES = ["split", "spinoff", "merger"]


def fetch_trades(cur) -> Dict[str, List[Trade]]:
    cur.execute(
        """
        SELECT ticker, trade_date, side, quantity, price FROM trades
        WHERE sleeve = 'long' AND instrument_type = 'equity'
        ORDER BY trade_date
        """
    )
    trades = defaultdict(list)
    for ticker, trade_date, side, quantity, price in cur.fetchall():
        trades[ticker].append(Trade(trade_date, side, float(quantity), float(price)))
    return dict(trades)


def fetch_splits(cur) -> Dict[str, List[Split]]:
    cur.execute("SELECT ticker, action_date, split_ratio FROM corporate_actions WHERE action_type = 'split'")
    splits = defaultdict(list)
    for ticker, action_date, ratio in cur.fetchall():
        splits[ticker].append(Split(action_date, float(ratio)))
    return dict(splits)


def fetch_dividends(cur) -> Dict[str, List[Dividend]]:
    cur.execute(
        "SELECT ticker, action_date, cash_per_share FROM corporate_actions WHERE action_type = 'cash_dividend'"
    )
    dividends = defaultdict(list)
    for ticker, action_date, cash_per_share in cur.fetchall():
        dividends[ticker].append(Dividend(action_date, float(cash_per_share)))
    return dict(dividends)


def fetch_unreviewed_spinoffs(cur, ticker: str) -> List[Tuple[date, dict]]:
    """Spinoffs nobody has dealt with yet, meaning resulting_ticker is empty."""
    cur.execute(
        """
        SELECT action_date, cash_or_stock_terms FROM corporate_actions
        WHERE ticker = %s AND action_type = 'spinoff' AND resulting_ticker IS NULL
        ORDER BY action_date
        """,
        (ticker,),
    )
    return cur.fetchall()


def save_reported_actions(cur, ticker: str, splits: List[Split], dividends: List[Dividend]) -> List[Split]:
    """Store events not stored yet. Returns the ordinary splits that were new.

    A stored row is never overwritten, so a correction made by hand stays.
    An odd "split" ratio is stored as a spinoff, which is what it nearly
    always is, with the ratio kept in cash_or_stock_terms. DESIGN.md §6.6
    asks for those to be reviewed by a person, so nothing is applied.
    """
    new_splits = []
    for split in splits:
        ordinary = is_ordinary_split(split.ratio)
        cur.execute(
            """
            INSERT INTO corporate_actions
                (ticker, action_date, action_type, split_ratio, cash_or_stock_terms, detected_by)
            SELECT %s, %s, %s, %s, %s, 'cron'
            WHERE NOT EXISTS (
                SELECT 1 FROM corporate_actions
                WHERE ticker = %s AND action_date = %s AND action_type = ANY(%s)
            )
            """,
            (
                ticker, split.ex_date, "split" if ordinary else "spinoff",
                split.ratio if ordinary else None,
                None if ordinary else json.dumps({"reported_ratio": split.ratio}),
                ticker, split.ex_date, STOCK_EVENT_TYPES,
            ),
        )
        if cur.rowcount and ordinary:
            new_splits.append(split)

    for dividend in dividends:
        cur.execute(
            """
            INSERT INTO corporate_actions (ticker, action_date, action_type, cash_per_share, detected_by)
            VALUES (%s, %s, 'cash_dividend', %s, 'cron')
            ON CONFLICT (ticker, action_date, action_type) DO NOTHING
            """,
            (ticker, dividend.ex_date, dividend.cash_per_share),
        )
    return new_splits


def update_position(cur, ticker: str, holding: Holding) -> bool:
    """Bring `positions` in line with the ledger after a split.

    market_value is left alone because a split doesn't change what the
    holding is worth. current_price is set so price x quantity still equals
    it. The row is created if missing: a sale typed in after a split but
    before the sync can close a position that still has shares left.

    Returns False if the row was already right.
    """
    cur.execute("SELECT quantity, avg_cost_basis FROM positions WHERE ticker = %s AND sleeve = 'long'", (ticker,))
    row = cur.fetchone()
    if row and abs(float(row[0]) - holding.quantity) < 1e-6 and abs(float(row[1]) - holding.avg_cost) < 1e-6:
        return False
    cur.execute(
        """
        INSERT INTO positions (ticker, sleeve, quantity, avg_cost_basis, purchase_date, last_updated)
        VALUES (%s, 'long', %s, %s, %s, NOW())
        ON CONFLICT (ticker, sleeve) DO UPDATE
            SET quantity = EXCLUDED.quantity,
                avg_cost_basis = EXCLUDED.avg_cost_basis,
                current_price = positions.market_value / EXCLUDED.quantity,
                last_updated = NOW()
        """,
        (ticker, holding.quantity, holding.avg_cost, holding.opened),
    )
    return True


def total_dividend_cash(cur, as_of: date) -> float:
    """Dividends earned by the long sleeve up to `as_of`, sold holdings included."""
    trades, splits, dividends = fetch_trades(cur), fetch_splits(cur), fetch_dividends(cur)
    return sum(
        dividend_cash(ticker_trades, splits.get(ticker, []), dividends.get(ticker, []), as_of)
        for ticker, ticker_trades in trades.items()
    )
