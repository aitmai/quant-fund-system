"""
Daily Stage 3 inference — DESIGN.md §3 Stage 3, §13 Phase 3.

Runs every weekday evening as part of the daily-picks pipeline (Stage
2 factor scoring -> THIS -> Stage 4 correlation filter -> Stage 5 risk
sizing -> top 10 in daily_picks). Does NOT train anything — loads
whatever model scripts/train_ml_ranking_model.py most recently
persisted to ml_models, and scores today's active universe against it.

Feature computation reuses src/scoring/monthly_features.py's
fetch_monthly_features() with months_back=1 — the SAME trailing-month
averaging the model was trained on, not that day's raw weekly z-score.
This is deliberate and important: feeding the model something other
than what it was trained on would be train/serve skew, and would
silently produce meaningless probabilities with no error anywhere to
catch it.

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
from src.scoring.model_spec import predict_proba_from_spec, validate_spec
from src.scoring.monthly_features import FEATURE_COLUMNS, fetch_monthly_features


def _warn_on_library_drift(model_version, library_versions):
    """Unpickling an sklearn estimator with a different build than wrote
    it is explicitly unsupported upstream: it raises
    InconsistentVersionWarning -- a WARNING -- and may load with changed
    behaviour rather than fail. This path has no way to detect that, so
    say so loudly instead of scoring silently.

    Warn rather than exit: halting the daily cron on a version bump
    would be a worse outcome than a flagged run, and rows written before
    migration 007 legitimately have no versions recorded. Models carrying
    a model_spec never reach this function.
    """
    import numpy as np
    import scipy
    import sklearn

    if not library_versions:
        print(
            f"  WARNING: model {model_version} predates migration 007, so it has no model_spec "
            f"and no recorded library versions. Scoring from the pickle, unverified. "
            f"Retrain to get an auditable, version-independent model.",
            file=sys.stderr,
        )
        return

    stored = library_versions if isinstance(library_versions, dict) else json.loads(library_versions)
    running = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
    drifted = {k: (stored.get(k), v) for k, v in running.items() if stored.get(k) not in (None, v)}
    if drifted:
        detail = ", ".join(f"{k}: trained on {was}, running {now}" for k, (was, now) in drifted.items())
        print(
            f"  WARNING: model {model_version} was pickled by a different build ({detail}). "
            f"Cross-version unpickling is unsupported and can change behaviour silently. "
            f"Retrain, or pin back, before trusting today's ranking.",
            file=sys.stderr,
        )


def _load_latest_model(cur):
    """Return (model_version, predict_proba_fn, coefficients, source).

    Prefers ml_models.model_spec -- the fitted numbers, applied in plain
    NumPy -- over model_blob, the pickle. The spec needs no sklearn and
    no particular library version, and it is what makes a published rank
    auditable. See src/scoring/model_spec.py.
    """
    cur.execute(
        """
        SELECT model_version, model_blob, feature_names, model_spec, library_versions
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
    model_version, model_blob, feature_names_json, model_spec_json, library_versions = row
    feature_names = feature_names_json if isinstance(feature_names_json, list) else json.loads(feature_names_json)
    if feature_names != FEATURE_COLUMNS:
        print(
            f"ERROR: model {model_version}'s feature_names {feature_names} don't match "
            f"the current FEATURE_COLUMNS {FEATURE_COLUMNS} — src/scoring/monthly_features.py "
            f"changed since this model was trained. Retrain before running inference.",
            file=sys.stderr,
        )
        sys.exit(1)

    if model_spec_json is not None:
        spec = model_spec_json if isinstance(model_spec_json, dict) else json.loads(model_spec_json)
        # Raises rather than scoring on a spec it cannot vouch for --
        # including a feature order that no longer matches, which would
        # silently score the wrong columns.
        validate_spec(spec, FEATURE_COLUMNS)

        def predict_proba_fn(X):
            return predict_proba_from_spec(spec, X.values, FEATURE_COLUMNS)

        coefficients = dict(zip(spec["feature_names"], spec["coefficients"]))
        return model_version, predict_proba_fn, coefficients, "model_spec"

    _warn_on_library_drift(model_version, library_versions)
    pipeline = pickle.loads(bytes(model_blob))

    def predict_proba_fn(X):
        return pipeline.predict_proba(X)[:, 1]

    coefficients = dict(zip(FEATURE_COLUMNS, pipeline.named_steps["classifier"].coef_[0].tolist()))
    return model_version, predict_proba_fn, coefficients, "model_blob (pickle)"


def main():
    parser = argparse.ArgumentParser(description="Score today's candidates against the latest Stage 3 model.")
    parser.add_argument("--score-date", help="Score as of this date, YYYY-MM-DD. Defaults to today.")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()
    score_date = date.fromisoformat(args.score_date) if args.score_date else date.today()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            model_version, predict_proba_fn, coefficients, model_source = _load_latest_model(cur)
        print(f"Scoring with {model_version} via {model_source}")

        with JobRun(conn, stage="ml_ranking", run_type="cron", triggered_by=args.triggered_by) as job:
            features = fetch_monthly_features(conn, score_date, months_back=1)
            # months_back=1 can return the trailing month AND the current
            # partial month depending on where score_date falls — keep
            # only the most recent month per ticker, so each ticker gets
            # exactly one row scored (matches training grain: one row
            # per ticker-month, not one row per ticker across two months).
            if features.empty:
                print(f"ERROR: no factor_scores found on/before {score_date} to build features from.", file=sys.stderr)
                sys.exit(1)
            latest_month = features["month"].max()
            features = features[features["month"] == latest_month].copy()

            X = features[FEATURE_COLUMNS]
            features["p_outperform"] = predict_proba_fn(X)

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

            job.note(f"scored {len(features)} tickers using model {model_version} (features from month {latest_month})")
            top_10 = features.sort_values("p_outperform", ascending=False).head(10)
            print(f"Scored {len(features)} tickers using model {model_version} (feature month: {latest_month})")
            print("Top 10 by P(outperform):")
            for row in top_10.itertuples(index=False):
                print(f"  {row.ticker:6s}  {row.p_outperform:.4f}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
