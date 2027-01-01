"""
Optional weekly factor snapshots for historical inspection.

Uses the same session-based factor calculation as the GUI. Daily ranking
and backtests recompute from market data and do not require this cache.

KNOWN LIMITATION (accepted for v1, decided 2026-07-14): scores against
TODAY's active universe applied retroactively, not actual historical S&P
500 membership at each past date. universe_changes only tracks
membership from whenever this project started syncing (not 3 years
back), so true point-in-time universe reconstruction isn't possible with
data currently in the DB. This is real survivorship bias in the v1
training set — revisit if/when a historical constituents data source is
added.

Every backfilled run is tagged triggered_by='backfill' in job_runs
(distinct from real cron/manual runs) — both for auditability and so
this script can resume cleanly after an interruption without redoing
completed dates or creating duplicate rows under a new run_id.

Usage:
    python scripts/backfill_factor_scores.py                     # full 3-year backfill, weekly (Mondays)
    python scripts/backfill_factor_scores.py --years 1            # shorter backfill, e.g. for testing
    python scripts/backfill_factor_scores.py --start 2024-01-01 --end 2024-06-01
"""

import argparse
import sys
from datetime import date, timedelta

sys.path.insert(0, ".")

# Must run BEFORE any `src.*` import below — see run_ingestion_cron.py
# for why placement matters (module-level env reads in provider files).
from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.job_run import JobRun
from src.scoring import run_factor_scoring
from src.scoring.market import closed_session
from src.scoring.point_in_time import sessions

BACKFILL_TRIGGERED_BY = "backfill"


def weekly_mondays(start: date, end: date):
    """Monday candidates before filtering for exchange holidays."""
    days_until_monday = (7 - start.weekday()) % 7
    current = start if start.weekday() == 0 else start + timedelta(days=days_until_monday)
    dates = []
    while current <= end:
        dates.append(current)
        current += timedelta(days=7)
    return dates


def already_backfilled_dates(conn) -> set:
    """Dates a PRIOR backfill run already completed — resumability, so
    re-running this script after an interruption doesn't redo finished
    work or create duplicate (ticker, score_date) rows under a new
    run_id (factor_scores' primary key includes run_id, so nothing would
    error, but it would silently waste computation and leave multiple
    backfill-origin rows for the same date, defeating the point of
    resumability)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT fs.score_date
            FROM factor_scores fs
            JOIN job_runs jr ON jr.run_id = fs.run_id
            WHERE jr.triggered_by = %s AND jr.status = 'complete'
            """,
            (BACKFILL_TRIGGERED_BY,),
        )
        return {row[0] for row in cur.fetchall()}


def run_backfill(conn, dates_to_run) -> dict:
    """Runs run_factor_scoring.run() for each date, one JobRun per date
    (mirrors how real cron logs each run individually). A failure on one
    date is logged and skipped rather than aborting the whole backfill —
    same "don't let one bad date stall everything" philosophy as the
    ingestion crons."""
    processed, failed = 0, 0
    for i, score_date in enumerate(dates_to_run, start=1):
        print(f"[{i}/{len(dates_to_run)}] Backfilling {score_date}...")
        try:
            with JobRun(conn, stage="factor_scoring", run_type="manual",
                        triggered_by=BACKFILL_TRIGGERED_BY) as job:
                summary = run_factor_scoring.run(conn, job=job, score_date=score_date)
            print(f"  -> {summary['scored_at_least_one']}/{summary['total_active']} scored")
            processed += 1
        except Exception as exc:
            print(f"  ERROR backfilling {score_date}: {exc}", file=sys.stderr)
            failed += 1
            continue
    return {"processed": processed, "failed": failed}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retroactively backfill factor_scores over already-ingested "
                    "price/fundamentals history (Phase 3 prep)."
    )
    parser.add_argument("--years", type=float, default=3.0,
                         help="How many years back from --end (default 3, weekly snapshots)")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD; overrides --years if given")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD; defaults to the last closed session")
    args = parser.parse_args()

    last = closed_session()
    end = min(date.fromisoformat(args.end), last) if args.end else last
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=int(args.years * 365))

    conn = get_connection()
    try:
        candidates = weekly_mondays(start, end)
        trading = set(sessions(start, end).date) if candidates else set()
        all_dates = [d for d in candidates if d in trading]
        already_done = already_backfilled_dates(conn)
        remaining = [d for d in all_dates if d not in already_done]

        print(
            f"Backfill plan: {len(all_dates)} weekly dates from {start} to {end} — "
            f"{len(already_done)} already done, {len(remaining)} remaining."
        )
        if not remaining:
            print("Nothing to do — all dates already backfilled.")
            return 0

        summary = run_backfill(conn, remaining)
        print(f"Backfill run complete: {summary['processed']} processed, {summary['failed']} failed.")
        return 1 if summary["failed"] and not summary["processed"] else 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
