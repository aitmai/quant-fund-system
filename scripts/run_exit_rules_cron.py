#!/usr/bin/env python3
"""
Exit rules for the long sleeve — DESIGN.md §3, writes exit_signals.

Meant to run daily, after Stage 3 (needs that day's ml_rankings):
  - stop_loss: every run, whatever the holding period.
  - requalification: once per quarter per position, after the minimum hold.
    A position that no longer ranks inside Stage 3's shortlist is flagged.
    Stage 4's output can't be used for this: it rejects every stock that is
    already held, so every holding would look unqualified.

Signals only. It never sells or touches positions/trades.

If a holding has no recent price, or a quarterly check is due but there is
no recent ranking, the signals that could be computed are still saved and
the run then fails. A stop-loss that silently isn't watching a position is
worse than a red job, and a failed run doesn't count as that quarter's
check, so it is retried next time.

Usage:
    python scripts/run_exit_rules_cron.py
    python scripts/run_exit_rules_cron.py --manual --triggered-by tony
"""

import argparse
import os
import sys
from datetime import date

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.exits.rules import ExitConfig, Holding, Ranking, evaluate, requalification_due
from src.job_run import JobRun

STAGE = "exit_rules"
STAGE3_SHORTLIST_SIZE = int(os.environ.get("STAGE3_SHORTLIST_SIZE", "50"))  # same setting Stage 4 reads
MAX_PRICE_AGE_DAYS = 7
MAX_RANKING_AGE_DAYS = 7
SPLIT_SUSPECT_DROP = 0.40  # a one-day fall this large is more often a split than a crash


def fetch_config(cur) -> ExitConfig:
    cur.execute("SELECT rule_type, threshold_value FROM exit_rules_config")
    thresholds = dict(cur.fetchall())
    if thresholds.get("min_hold") is None or thresholds.get("stop_loss") is None:
        raise RuntimeError("exit_rules_config needs a threshold for min_hold and stop_loss")
    return ExitConfig(
        min_hold_quarters=int(thresholds["min_hold"]),
        stop_loss=float(thresholds["stop_loss"]),
        shortlist_size=STAGE3_SHORTLIST_SIZE,
    )


def fetch_holdings(cur, today):
    """(holdings with a recent price, tickers without one)."""
    cur.execute(
        """
        SELECT p.ticker, p.avg_cost_basis, p.purchase_date, latest.close
        FROM positions p
        LEFT JOIN LATERAL (
            SELECT close FROM price_history h
            WHERE h.ticker = p.ticker AND h.close IS NOT NULL
              AND h.date <= %s AND h.date >= %s::date - %s
            ORDER BY h.date DESC LIMIT 1
        ) latest ON TRUE
        WHERE p.sleeve = 'long' AND p.quantity > 0
        ORDER BY p.ticker
        """,
        (today, today, MAX_PRICE_AGE_DAYS),
    )
    holdings, unpriced = [], []
    for ticker, avg_cost, purchase_date, close in cur.fetchall():
        if close is None or not avg_cost:
            unpriced.append(ticker)
        else:
            holdings.append(Holding(ticker, float(avg_cost), purchase_date, float(close)))
    return holdings, unpriced


def fetch_rankings(cur, today):
    """{ticker: Ranking} from the latest Stage 3 run, or None if there is no
    recent one."""
    cur.execute(
        """
        SELECT r.ticker, r.p_outperform
        FROM ml_rankings r
        WHERE r.run_id = (
            SELECT r2.run_id FROM ml_rankings r2
            JOIN job_runs j ON j.run_id = r2.run_id
            WHERE r2.score_date <= %s AND r2.score_date >= %s::date - %s
            ORDER BY r2.score_date DESC, j.start_time DESC LIMIT 1
        )
        ORDER BY r.p_outperform DESC, r.ticker
        """,
        (today, today, MAX_RANKING_AGE_DAYS),
    )
    rows = cur.fetchall()
    if not rows:
        return None
    return {ticker: Ranking(rank, float(score)) for rank, (ticker, score) in enumerate(rows, start=1)}


def fetch_last_check(cur, today):
    cur.execute(
        "SELECT MAX(start_time::date) FROM job_runs WHERE stage = %s AND status = 'complete' AND start_time::date < %s",
        (STAGE, today),
    )
    return cur.fetchone()[0]


def largest_one_day_drop(cur, ticker, since):
    cur.execute(
        """
        SELECT MIN(close / NULLIF(previous, 0)) FROM (
            SELECT close, LAG(close) OVER (ORDER BY date) AS previous
            FROM price_history WHERE ticker = %s AND (%s::date IS NULL OR date >= %s)
        ) moves
        """,
        (ticker, since, since),
    )
    ratio = cur.fetchone()[0]
    return 0.0 if ratio is None else 1 - float(ratio)


def save_signals(cur, signals, today, run_id):
    # Replace the day's rows so a rerun doesn't duplicate them (same pattern
    # as Stages 3-5).
    cur.execute("DELETE FROM exit_signals WHERE signal_date = %s", (today,))
    for s in signals:
        cur.execute(
            """
            INSERT INTO exit_signals
                (ticker, signal_date, rule_triggered, current_score, current_rank, unrealized_pnl_pct, run_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (s.ticker, today, s.rule, s.score, s.rank, s.unrealized_pnl_pct, run_id),
        )


def run(conn, job, today=None) -> list:
    today = today or date.today()
    with conn:
        with conn.cursor() as cur:
            config = fetch_config(cur)
            holdings, unpriced = fetch_holdings(cur, today)
            rankings = fetch_rankings(cur, today)
            last_check = fetch_last_check(cur, today)

            signals, unchecked = [], []
            for holding in holdings:
                due = requalification_due(holding, today, last_check, config)
                if due and rankings is None:
                    unchecked.append(holding.ticker)
                    due = False
                signals += evaluate(holding, (rankings or {}).get(holding.ticker), due, config)

            save_signals(cur, signals, today, job.run_id)

            purchase_dates = {h.ticker: h.purchase_date for h in holdings}
            for s in signals:
                if s.rule != "stop_loss":
                    continue
                drop = largest_one_day_drop(cur, s.ticker, purchase_dates[s.ticker])
                if drop >= SPLIT_SUSPECT_DROP:
                    job.note(f"{s.ticker}: stop_loss follows a {drop:.0%} one-day fall — check for a stock split before selling")

    job.note(f"checked {len(holdings)} holdings, {len(signals)} signals")
    problems = []
    if unpriced:
        problems.append(f"no price in the last {MAX_PRICE_AGE_DAYS} days, stop-loss not checked: {', '.join(unpriced)}")
    if unchecked:
        problems.append(f"quarterly check due but no recent ml_rankings: {', '.join(unchecked)}")
    if problems:
        raise RuntimeError("; ".join(problems))
    return signals


def main() -> int:
    parser = argparse.ArgumentParser(description="Flag long positions that hit an exit rule.")
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()

    conn = get_connection()
    try:
        run_type = "manual" if args.manual else "cron"
        with JobRun(conn, stage=STAGE, run_type=run_type, triggered_by=args.triggered_by) as job:
            signals = run(conn, job)
        print(f"{len(signals)} exit signal(s)")
        for s in signals:
            rank = f"rank {s.rank}" if s.rank else "not ranked"
            print(f"  {s.ticker:6s} {s.rule:16s} P&L {s.unrealized_pnl_pct:+.1f}%  {rank}")
        return 0
    except Exception as exc:
        print(f"ERROR: exit rules failed: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
