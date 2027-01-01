"""
Daily Stage 3 inference — DESIGN.md §3 Stage 3, §13 Phase 3.

Runs every weekday evening as part of the daily-picks pipeline (Stage
2 factor scoring -> THIS -> Stage 4 correlation filter -> Stage 5 risk
sizing -> top 10 in daily_picks). Does NOT train anything — loads
whatever model scripts/train_ml_ranking_model.py most recently
persisted to ml_models, and scores today's active universe against it.

Features come from src/scoring/monthly_features.py's
fetch_trailing_month_features(): each ticker's mean factor scores over
the month ending on the latest score date — the same one-month span a
training row averages, on every day of the month. (It used to take the
current CALENDAR month, which on the 1st trading day is a single day's
scores: train/serve skew that raised no error. See
trailing_month_features() for the details.)

Usage:
    python scripts/run_ml_ranking_cron.py
    python scripts/run_ml_ranking_cron.py --score-date 2026-07-15
"""

import argparse
import json
import pickle
import sys
from datetime import date

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

from src.db import get_connection
from src.job_run import JobRun
from src.scoring.monthly_features import FEATURE_COLUMNS, fetch_trailing_month_features


def _load_latest_model(cur):
    cur.execute(
        """
        SELECT model_version, model_blob, feature_names
        FROM ml_models
        ORDER BY trained_at DESC
        LIMIT 1
        """
    )
    row = cur.fetchone()
    if not row:
        print(
            "ERROR: no model found in ml_models. Run scripts/train_ml_ranking_model.py first.",
            file=sys.stderr,
        )
        sys.exit(1)
    model_version, model_blob, feature_names_json = row
    feature_names = feature_names_json if isinstance(feature_names_json, list) else json.loads(feature_names_json)
    if feature_names != FEATURE_COLUMNS:
        print(
            f"ERROR: model {model_version}'s feature_names {feature_names} don't match "
            f"the current FEATURE_COLUMNS {FEATURE_COLUMNS} — src/scoring/monthly_features.py "
            f"changed since this model was trained. Retrain before running inference.",
            file=sys.stderr,
        )
        sys.exit(1)
    pipeline = pickle.loads(bytes(model_blob))
    return model_version, pipeline


def main():
    parser = argparse.ArgumentParser(description="Score today's candidates against the latest Stage 3 model.")
    parser.add_argument("--score-date", help="Score as of this date, YYYY-MM-DD. Defaults to today.")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()
    score_date = date.fromisoformat(args.score_date) if args.score_date else date.today()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            model_version, pipeline = _load_latest_model(cur)

        with JobRun(conn, stage="ml_ranking", run_type="cron", triggered_by=args.triggered_by) as job:
            # One row per ticker scored on the latest score date, averaged
            # over the month ending on that date.
            features = fetch_trailing_month_features(conn, score_date)
            if features.empty:
                print(f"ERROR: no factor_scores found on/before {score_date} to build features from.", file=sys.stderr)
                sys.exit(1)
            window = f"{features['window_start'].iloc[0]} to {features['window_end'].iloc[0]}"
            median_dates = int(features["n_score_dates"].median())

            X = features[FEATURE_COLUMNS]
            p_outperform = pipeline.predict_proba(X)[:, 1]
            features["p_outperform"] = p_outperform

            classifier = pipeline.named_steps["classifier"]
            coefficients = dict(zip(FEATURE_COLUMNS, classifier.coef_[0].tolist()))

            with conn:
                with conn.cursor() as cur:
                    # Delete any existing rows for this score_date BEFORE
                    # inserting fresh ones — within the same transaction,
                    # so a rerun atomically REPLACES the day's scores
                    # instead of accumulating a second copy alongside the
                    # first. Read-side queries already defend against
                    # this (scoped to "most recent run"), but that only
                    # papers over duplicates after the fact; this stops
                    # them from being written at all, which is the real
                    # fix (found live 2026-07-15 — see run_risk_sizing_cron.py's
                    # and get_signal_vs_execution's fix notes for the
                    # full multi-stage story this bug caused).
                    cur.execute("DELETE FROM ml_rankings WHERE score_date = %s", (score_date,))
                    for row in features.itertuples(index=False):
                        cur.execute(
                            """
                            INSERT INTO ml_rankings (ticker, score_date, p_outperform, model_version,
                                                      feature_importance, run_type, run_id)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (ticker, score_date, run_id) DO UPDATE
                                SET p_outperform = EXCLUDED.p_outperform
                            """,
                            (row.ticker, score_date, float(row.p_outperform), model_version,
                             json.dumps(coefficients), "cron", job.run_id),
                        )

            job.note(
                f"scored {len(features)} tickers using model {model_version} "
                f"(features {window}, median {median_dates} score dates per ticker)"
            )
            top_10 = features.sort_values("p_outperform", ascending=False).head(10)
            print(
                f"Scored {len(features)} tickers using model {model_version} "
                f"(features {window}, median {median_dates} score dates per ticker)"
            )
            print("Top 10 by P(outperform):")
            for row in top_10.itertuples(index=False):
                print(f"  {row.ticker:6s}  {row.p_outperform:.4f}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
