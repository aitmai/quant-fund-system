"""
Bring held positions up to date with splits and dividends (DESIGN.md §6.6).

Run once per trading day, BEFORE recording that day's trades and before
compute_portfolio_snapshot.py. For every stock the long sleeve has traded:
  1. Fetches splits and dividends since the first trade and stores new
     ones in corporate_actions.
  2. If there was a split, recomputes shares and average cost from the
     trades ledger and updates `positions`.
Dividend cash is not written here. compute_portfolio_snapshot.py adds it
to cash_balance from the stored rows.

Safe to run twice or after a gap: everything is recomputed from the
ledger, nothing is multiplied in place.

Exits 1 if any ticker could not be fetched or reconciled, or if something
needs a person to look at it, so it never looks fine when it isn't. The
other tickers are still processed.

KNOWN LIMITATIONS:
  - Spinoffs, and splits with unusual ratios, are stored as 'spinoff' but
    not applied: the new company's shares have to be entered by hand, and
    NAV is too low by their value until then. They are reported on every
    run until resulting_ticker is filled in. If one really was a split,
    change its action_type to 'split' and set split_ratio instead.
  - A sale recorded after a split but before this script ran has the old
    average cost in realized_pnl. That is reported, not rewritten.
  - Fractions of a share left by a split (3:2 on 5 shares) are kept as
    fractions. A broker would pay them out in cash.
  - Yahoo only. Tiingo also has this data but isn't used as a fallback.

Usage:
    python scripts/sync_corporate_actions.py
"""

import argparse
import os
import sys
import time
from datetime import date

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.job_run import JobRun
from src.portfolio import ledger
from src.portfolio.corporate_actions import LedgerError, replay
from src.providers.corporate_actions_provider import fetch_reported_actions
from src.providers.price_provider_base import PriceProviderError

REQUEST_DELAY_SECONDS = float(os.environ.get("PRICE_REQUEST_DELAY_SECONDS", "0.5"))
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("PRICE_MAX_CONSECUTIVE_FAILURES", "15"))


def sync_ticker(cur, ticker, trades, reported, as_of):
    """Returns (messages, problems) for one ticker."""
    messages, problems = [], []
    new_splits = ledger.save_reported_actions(cur, ticker, reported.splits, reported.dividends)
    splits = ledger.fetch_splits(cur).get(ticker, [])

    def held_going_into(day):
        return replay([t for t in trades if t.trade_date < day], splits, day).quantity > 0

    for day, terms in ledger.fetch_unreviewed_spinoffs(cur, ticker):
        if held_going_into(day):
            problems.append(f"{ticker}: spinoff or unusual split on {day} {terms or ''}, review by hand")
    for split in new_splits:
        sold_since = any(t.side == "sell" and t.trade_date >= split.ex_date for t in trades)
        if sold_since and held_going_into(split.ex_date):
            problems.append(f"{ticker}: sold after the {split.ex_date} split but before it was synced, "
                            f"check realized_pnl")

    if any(held_going_into(s.ex_date) for s in splits):
        holding = replay(trades, splits, as_of)
        if holding.quantity and ledger.update_position(cur, ticker, holding):
            messages.append(f"{ticker}: now {holding.quantity:g} shares at average cost {holding.avg_cost:.4f}")
    return messages, problems


def run(conn, job, as_of):
    """Syncs every traded ticker. Returns the list of problems found."""
    with conn.cursor() as cur:
        trades_by_ticker = ledger.fetch_trades(cur)

    problems, failures_in_a_row = [], 0
    for i, (ticker, trades) in enumerate(sorted(trades_by_ticker.items())):
        if i and REQUEST_DELAY_SECONDS > 0:
            time.sleep(REQUEST_DELAY_SECONDS)
        try:
            reported = fetch_reported_actions(ticker, since=trades[0].trade_date)
            failures_in_a_row = 0
            with conn:  # one transaction per ticker, so one failure can't undo the rest
                with conn.cursor() as cur:
                    messages, found = sync_ticker(cur, ticker, trades, reported, as_of)
            problems += found
            for message in messages:
                print(message)
                job.note(message)
        except LedgerError as exc:
            problems.append(f"{ticker}: ledger doesn't add up, position left alone: {exc}")
        except PriceProviderError as exc:
            problems.append(f"{ticker}: not checked: {exc}")
            failures_in_a_row += 1
            if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                problems.append(f"stopped after {failures_in_a_row} failures in a row")
                break
    job.note(f"checked {len(trades_by_ticker)} tickers, {len(problems)} problems")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Apply splits and dividends to held positions.")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()

    conn = get_connection()
    try:
        with JobRun(conn, stage="corporate_actions", run_type="manual", triggered_by=args.triggered_by) as job:
            problems = run(conn, job, date.today())
            if problems:
                sys.exit("NEEDS ATTENTION:\n  " + "\n  ".join(problems))
        print("Corporate actions are up to date.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
