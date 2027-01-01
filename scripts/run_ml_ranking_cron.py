"""Publish rankings for an explicit XNYS session or the latest closed session."""

import argparse
import sys
from datetime import date

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.scoring.ml_ranking import RankingUnavailable, run


def main():
    parser = argparse.ArgumentParser(description="Rebuild the rolling model and publish the session ranking.")
    parser.add_argument("--score-date", type=date.fromisoformat, default=None, help="YYYY-MM-DD, defaults to the latest closed XNYS session.")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()
    conn = get_connection()
    try:
        result = run(conn, args.score_date, run_type="cron", triggered_by=args.triggered_by)
    except RankingUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    print(f"Scored {len(result.scores)} tickers using model {result.model_version} (session: {result.score_date}, label cutoff: {result.label_end})")
    print("Top 10 by P(outperform):")
    for ticker, probability in result.scores[:10]:
        print(f"  {ticker:6s}  {probability:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
