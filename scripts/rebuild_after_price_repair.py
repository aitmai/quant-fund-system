"""
Rebuilds factor scores and training labels computed from incomplete prices.

Price ingestion repairs price_history by itself, but scores and labels
already written from the damaged prices stay as they were. This redoes
every date that was scored, not only the Mondays backfill_factor_scores.py
covers. Previews by default; nothing is written without --apply.

Scores are added as a new run per date, so the old ones remain for audit.
Labels have no run_id and are replaced.

Usage:
    python scripts/rebuild_after_price_repair.py --since 2026-08-01
    python scripts/rebuild_after_price_repair.py --since 2026-08-01 --apply
"""

import argparse
import sys
from datetime import date

sys.path.insert(0, ".")

# Must run BEFORE any `src.*` import below — see run_ingestion_cron.py
# for why placement matters (module-level env reads in provider files).
from dotenv import load_dotenv
load_dotenv()

from scripts.backfill_factor_scores import run_backfill
from src.db import get_connection
from src.market_calendar import sessions_ending
from src.scoring import compute_labels
from src.scoring.price_health import check_price_history


def scored_dates_since(conn, since: date) -> list:
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT score_date FROM factor_scores WHERE score_date >= %s ORDER BY score_date",
                (since,),
            )
            return [row[0] for row in cur.fetchall()]


def rebuild(conn, since: date, apply: bool) -> int:
    """Returns the number of score dates that failed."""
    print(check_price_history(conn))
    dates = scored_dates_since(conn, since)
    # A label looks forward, so those from one horizon earlier are affected too.
    labels_since = sessions_ending(since, compute_labels.HORIZON_TRADING_DAYS + 1)[0]
    print(f"{len(dates)} score dates since {since} to rescore; labels since {labels_since} to recompute.")
    if not apply:
        print("Preview only. Add --apply to write.")
        return 0

    scores = run_backfill(conn, dates)
    labels = compute_labels.compute_labels(conn, recompute_since=labels_since)
    print(f"Done. Scores: {scores}. Labels: {labels}.")
    return scores["failed"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild scores and labels after price_history was repaired.")
    parser.add_argument("--since", type=date.fromisoformat, required=True,
                        help="YYYY-MM-DD; the first session that was missing")
    parser.add_argument("--apply", action="store_true", help="Write the changes (default: preview)")
    args = parser.parse_args()

    conn = get_connection()
    try:
        return 1 if rebuild(conn, args.since, args.apply) else 0
    except Exception as exc:
        print(f"ERROR: rebuild failed: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
