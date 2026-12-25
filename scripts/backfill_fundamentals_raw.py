"""
Raw fundamentals backfill — populates `fundamentals_raw` (the raw XBRL
line items `fundamentals` ingestion discards) for tickers that already
exist in `universe`.

New fundamentals ingestion writes `fundamentals_raw` going forward, but
tickers ingested before migrations/006_fundamentals_raw.sql have no raw
rows yet — this one-off backfill walks every ticker with a CIK and
re-runs the same extraction. Deliberately separate from the shared
ingestion cron loop: no ingestion_state/budget bookkeeping here, just a
direct upsert (idempotent on (ticker, report_date), so re-running after
an interruption is safe).

Usage:
    python scripts/backfill_fundamentals_raw.py               # full universe
    python scripts/backfill_fundamentals_raw.py --limit 25    # pilot
"""

import argparse
import sys
import time

sys.path.insert(0, ".")

# Must run BEFORE any `src.*` import below — see run_ingestion_cron.py
# for why placement matters (module-level env reads in provider files).
from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.job_run import JobRun
from src.ingestion import fundamentals_ingestion
from src.providers.price_provider_base import PriceProviderError
from src.providers.sec_edgar_provider import SECEdgarProvider


def get_tickers_with_cik(conn, limit=None):
    """Every universe ticker that has a CIK on file (active or not — a
    manually-added or temporarily-inactive ticker still has useful XBRL
    history), ordered by ticker for deterministic, resumable runs."""
    with conn.cursor() as cur:
        sql = """
            SELECT ticker, cik
            FROM universe
            WHERE cik IS NOT NULL AND cik <> ''
            ORDER BY ticker
        """
        params = ()
        if limit is not None:
            sql += " LIMIT %s"
            params = (limit,)
        cur.execute(sql, params)
        return cur.fetchall()


def run_backfill(conn, limit=None) -> dict:
    targets = get_tickers_with_cik(conn, limit)
    processed = 0
    succeeded = 0
    failed = 0
    rows_upserted = 0

    try:
        provider = SECEdgarProvider()
    except PriceProviderError as exc:
        print(f"ERROR: could not initialize SECEdgarProvider: {exc}", file=sys.stderr)
        return {"processed": 0, "succeeded": 0, "failed": 0, "rows_upserted": 0}

    for i, (ticker, cik) in enumerate(targets, start=1):
        processed += 1
        try:
            raw_rows = provider.fetch_fundamentals_raw(ticker, cik)
            fundamentals_ingestion.upsert_fundamentals_raw_rows(conn, raw_rows)
            rows_upserted += len(raw_rows)
            succeeded += 1
            print(f"[{i}/{len(targets)}] {ticker}: upserted {len(raw_rows)} raw rows")
        except PriceProviderError as exc:
            print(f"[{i}/{len(targets)}] ERROR {ticker}: {exc}", file=sys.stderr)
            failed += 1

        if fundamentals_ingestion.REQUEST_DELAY_SECONDS > 0:
            time.sleep(fundamentals_ingestion.REQUEST_DELAY_SECONDS)

    return {
        "processed": processed,
        "succeeded": succeeded,
        "failed": failed,
        "rows_upserted": rows_upserted,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-off backfill of fundamentals_raw (raw XBRL line items) for every "
                    "ticker in universe with a CIK."
    )
    parser.add_argument("--limit", type=int, default=None, help="only the first N tickers (testing)")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()

    conn = get_connection()
    try:
        with JobRun(conn, stage="fundamentals_raw_backfill", run_type="manual",
                    triggered_by=args.triggered_by) as job:
            summary = run_backfill(conn, args.limit)
            job.note(
                f"processed={summary['processed']} succeeded={summary['succeeded']} "
                f"failed={summary['failed']} rows_upserted={summary['rows_upserted']}"
            )
        print(
            f"Backfill complete: processed={summary['processed']} succeeded={summary['succeeded']} "
            f"failed={summary['failed']} rows_upserted={summary['rows_upserted']}."
        )
        return 1 if summary["failed"] and not summary["succeeded"] else 0
    except Exception as exc:
        print(f"ERROR: fundamentals_raw backfill failed: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
