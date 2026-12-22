"""
Shared monthly feature aggregation for Stage 3 (ML Ranking) — DESIGN.md
§3 Stage 3, §13 Phase 3.

Both the training script and the daily inference cron need to turn raw
weekly factor_scores rows into the SAME monthly-averaged feature
representation the model was actually fit on — this module is the one
place that logic lives, so training and serving can never quietly drift
apart (a classic source of silent model degradation: if inference fed
raw weekly z-scores while the model was trained on monthly averages,
predictions would be systematically wrong without any error being
raised anywhere).

FEATURE_COLUMNS defines both the feature set AND their order — the
trained model's coefficients are positional, so this list's order must
stay stable across training and inference. Change it only by retraining
immediately after.
"""

from datetime import date
from typing import Optional

import pandas as pd

FEATURE_COLUMNS = ["momentum_z", "quality_z", "value_z", "lowvol_z"]

# Matches src/scoring/compute_labels.py's TOP_DECILE_THRESHOLD default —
# kept as a separate constant (not imported) because this module governs
# the MONTHLY label recomputation, a deliberately different grain than
# compute_labels.py's weekly one; the two are conceptually related but
# not the same computation, so an independent constant avoids implying
# a tighter coupling than actually exists.
MONTHLY_TOP_DECILE_THRESHOLD = 0.90


def latest_run_per_score_date(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, score_date): the one written by the most
    recent scoring run for that date.

    factor_scores' PRIMARY KEY is (ticker, score_date, run_id) — every
    run is kept as its own row on purpose, for audit history. A date
    scored more than once (a manual re-run after a data fix, a backfill
    covering a date the cron also scored) therefore has several rows per
    ticker. Averaging them all, as this module used to, does two wrong
    things at once: that date counts double or triple in the monthly
    mean, and the superseded values — the ones the re-run existed to
    replace — still feed the model. src/gui/queries.py's
    get_latest_factor_scores() had the same problem and the same cure.

    weekly columns: ticker, score_date, run_id, run_started_at, plus the
    feature columns. "Most recent" is job_runs.start_time, since run_id
    is a random UUID and sorts in no useful order. A row whose run has no
    job_runs entry (run_factor_scoring.run() called without a JobRun) has
    no start time and loses to any row that has one; remaining ties go to
    the larger run_id, so the choice is at least the same on every call.
    """
    if weekly.empty:
        return weekly
    ordered = weekly.sort_values(
        ["ticker", "score_date", "run_started_at", "run_id"],
        ascending=[True, True, False, False],
        na_position="last",
    )
    return ordered.drop_duplicates(subset=["ticker", "score_date"], keep="first").reset_index(drop=True)


def monthly_features_from_weekly(weekly: pd.DataFrame) -> pd.DataFrame:
    """Pure half of fetch_monthly_features(): raw factor_scores rows in,
    one row per (ticker, month) out — each feature the mean of that
    ticker's z-scores over the month's score dates, each score date
    counted once (see latest_run_per_score_date).

    A NULL z-score is left out of that factor's mean, never counted as 0;
    a ticker with no value for a factor all month gets NaN for it, which
    training's imputer then handles. Same "missing is not zero" rule as
    zscore.py.
    """
    columns = ["ticker", "month"] + FEATURE_COLUMNS
    if weekly.empty:
        return pd.DataFrame(columns=columns)

    latest = latest_run_per_score_date(weekly).copy()
    # NUMERIC comes back from psycopg2 as Decimal and NULL as None, in an
    # object column — cast before averaging (same boundary cast as
    # data_fetch.fetch_price_panel).
    for column in FEATURE_COLUMNS:
        latest[column] = pd.to_numeric(latest[column], errors="coerce").astype(float)
    latest["month"] = latest["score_date"].map(lambda d: d.replace(day=1))

    monthly = latest.groupby(["ticker", "month"], as_index=False)[FEATURE_COLUMNS].mean()
    return monthly.sort_values(["month", "ticker"]).reset_index(drop=True)[columns]


def fetch_monthly_features(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Aggregate factor_scores into one row per (ticker, month): the mean
    of each factor's weekly z-scores within that month, for months up to
    and including as_of_date's month. Where a score date was run more
    than once, only its most recent run is used.

    months_back, if given, limits to the trailing N months (a rolling
    window) — pass None for all available history (used by inference,
    which only needs the single most recent month; the training script
    applies its own 36-month trim on top of whatever this returns).

    Returns columns: ticker, month (first-of-month date), momentum_z,
    quality_z, value_z, lowvol_z — one row per (ticker, month).
    """
    # LEFT JOIN, not JOIN: a row from a run with no job_runs entry must
    # still be usable when it is the only one for its date.
    query = """
        SELECT fs.ticker, fs.score_date, fs.momentum_z, fs.quality_z,
               fs.value_z, fs.lowvol_z, fs.run_id,
               jr.start_time AS run_started_at
        FROM factor_scores fs
        LEFT JOIN job_runs jr ON jr.run_id = fs.run_id
        WHERE fs.score_date <= %s
    """
    params = [as_of_date]
    if months_back is not None:
        query += " AND fs.score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])

    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        colnames = [desc[0] for desc in cur.description]
    weekly = pd.DataFrame(rows, columns=colnames)

    superseded = len(weekly) - len(latest_run_per_score_date(weekly))
    if superseded:
        print(
            f"  NOTE: {superseded} of {len(weekly)} factor_scores rows come from a run that a later "
            f"run of the same score_date replaced; left out of the monthly features."
        )
    return monthly_features_from_weekly(weekly)


def fetch_monthly_labels(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Aggregate training_labels into one row per (ticker, month): the
    mean forward_return_pct within that month, then re-derive a monthly
    top-decile label by ranking that mean CROSS-SECTIONALLY within each
    month — deliberately NOT an average of the already-computed weekly
    0/1 outperform_label flags (averaging binary flags would produce
    fractional labels like 0.4, which isn't a usable classification
    target and also isn't what "top decile" means at monthly grain).
    Recomputing the decile against monthly-averaged returns keeps the
    same "relative to peers that period" definition compute_labels.py
    uses, just applied at the coarser grain this model trains on.

    Returns columns: ticker, month, forward_return_pct (monthly mean),
    outperform_label (0/1, recomputed at monthly grain).
    """
    query = """
        SELECT ticker, date_trunc('month', score_date)::date AS month,
               AVG(forward_return_pct) AS forward_return_pct
        FROM training_labels
        WHERE score_date <= %s
    """
    params = [as_of_date]
    if months_back is not None:
        query += " AND score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])
    query += " GROUP BY ticker, date_trunc('month', score_date)"

    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        colnames = [desc[0] for desc in cur.description]
    df = pd.DataFrame(rows, columns=colnames)
    if df.empty:
        df["outperform_label"] = pd.Series(dtype=int)
        return df

    # Cross-sectional top-decile rank WITHIN each month, across tickers.
    df["outperform_label"] = (
        df.groupby("month")["forward_return_pct"]
        .rank(pct=True, method="average")
        .ge(MONTHLY_TOP_DECILE_THRESHOLD)
        .astype(int)
    )
    return df


def build_monthly_dataset(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Join monthly features + monthly labels on (ticker, month).
    Rows without a label (too recent — forward window hasn't concluded)
    are naturally dropped by the inner join; that's correct for
    TRAINING (can't train on an unknown outcome) but this function is
    also reused for the label-free case by callers who only need
    fetch_monthly_features() directly for inference, not this join.
    """
    features = fetch_monthly_features(conn, as_of_date, months_back)
    labels = fetch_monthly_labels(conn, as_of_date, months_back)
    merged = features.merge(labels[["ticker", "month", "outperform_label"]], on=["ticker", "month"], how="inner")
    return merged
