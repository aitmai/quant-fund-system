"""Archive the same monthly fit used by daily ranking and historical simulation."""
import argparse
import pickle
import sys
from datetime import date
from uuid import uuid4

sys.path.insert(0, ".")

from dotenv import load_dotenv
from psycopg2.extras import Json, RealDictCursor

from src.backtest import InputError
from src.db import get_connection
from src.job_run import JobRun
from src.scoring.market import closed_session, load_market
from src.scoring.point_in_time import WINDOW_MONTHS, rank_history


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-date", type=date.fromisoformat, help="Closed XNYS session (YYYY-MM-DD)")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()
    conn = get_connection()
    try:
        with JobRun(conn, stage="train_ml_ranking_model", run_type="manual", triggered_by=args.triggered_by) as job:
            day = closed_session(args.as_of_date)
            with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                market = load_market(cur, day, day)
            fitted = {}
            scores = rank_history(market.bars, market.filings, market.calendar, market.calendar[-1], fitted=fitted)
            if not fitted:
                raise InputError("No usable ranking. Allow at least 12 mature training months, price history and sector peers.")
            version, (model, rows, first, last, cutoff) = fitted.popitem()
            coefficients = scores.attrs["weights"][version]
            archive_id = f"{version}-{uuid4().hex[:12]}"
            with conn, conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO ml_models
                        (model_version, model_type, retrain_mode, training_window_months, feature_names,
                         coefficients, intercept, training_row_count, training_month_range_start,
                         training_month_range_end, model_blob, run_type, run_id, notes)
                    VALUES (%s,'logistic_regression',%s,%s,%s,%s,%s,%s,%s,%s,%s,'manual',%s,%s)
                """, (archive_id, f"rolling_monthly_{WINDOW_MONTHS}mo", WINDOW_MONTHS,
                      Json(list(coefficients)), Json(coefficients), float(model[-1].intercept_[0]),
                      rows, first, last, pickle.dumps(model), job.run_id, f"session={day} label_end={cutoff}"))
            job.note(f"archived {archive_id} with {rows} samples through {cutoff}")
            print(f"Archived {archive_id} for {day} using {rows} samples, label cutoff {cutoff}")
        return 0
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
