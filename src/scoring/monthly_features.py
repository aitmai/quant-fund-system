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

from datetime import date, datetime, timedelta
import math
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

# Matches src/scoring/compute_labels.py's default 21-trading-day forward
# horizon so multi-horizon rows in training_labels are never averaged
# together silently.
DEFAULT_HORIZON_TRADING_DAYS = 21


def label_maturity_calendar_days(horizon_trading_days: int) -> int:
    """Conservative calendar-day buffer required for a forward-return label
    of `horizon_trading_days` trading days to have concluded.

    Uses 7/5 calendar-to-trading-day scaling plus a 4-day weekend/start-day
    margin and 1 day per ~21 trading days for US market holidays (35 days
    for the default 21-trading-day horizon), without adding an external
    market-calendar dependency.
    """
    if horizon_trading_days < 1:
        raise ValueError(f"horizon_trading_days must be >= 1, got {horizon_trading_days}")
    return math.ceil(horizon_trading_days * 7 / 5) + 4 + (horizon_trading_days // 21)


def _coerce_date(value) -> Optional[date]:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _fetch_dataframe(conn, query: str, params: list, expected_cols: list) -> pd.DataFrame:
    """Execute `query` and return a DataFrame, falling back to `expected_cols`
    when a mocked cursor does not populate `cursor.description`."""
    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        colnames = (
            [desc[0] for desc in cur.description]
            if isinstance(cur.description, (list, tuple)) and cur.description
            else expected_cols
        )
    return pd.DataFrame(rows, columns=colnames)


def fetch_monthly_features(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Aggregate factor_scores into one row per (ticker, month): the mean
    of each factor's weekly z-scores within that month, for months up to
    and including as_of_date's month.

    Deduplicates factor_scores per (ticker, score_date) before averaging
    so repeated runs on the same date (factor_scores PK includes run_id)
    keep only the latest run and never overweight that date in the month.

    months_back, if given, limits to the trailing N months (a rolling
    window) — pass None for all available history (used by inference,
    which only needs the single most recent month; the training script
    applies its own 36-month trim on top of whatever this returns).

    Returns columns: ticker, month (first-of-month date), momentum_z,
    quality_z, value_z, lowvol_z — one row per (ticker, month).
    """
    # factor_scores PK is (ticker, score_date, run_id), where run_id is a
    # random UUID suffix — join job_runs (LEFT JOIN so rows without a
    # job_runs record aren't dropped) and keep the latest run per
    # (ticker, score_date) before computing monthly means.
    query = """
        WITH deduped_factor_scores AS (
            SELECT
                fs.ticker,
                fs.score_date,
                fs.momentum_z,
                fs.quality_z,
                fs.value_z,
                fs.lowvol_z,
                ROW_NUMBER() OVER (
                    PARTITION BY fs.ticker, fs.score_date
                    ORDER BY jr.start_time DESC NULLS LAST, fs.run_id DESC NULLS LAST
                ) AS rn
            FROM factor_scores fs
            LEFT JOIN job_runs jr ON jr.run_id = fs.run_id
            WHERE fs.score_date <= %s
    """
    params = [as_of_date]
    if months_back is not None:
        query += " AND fs.score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])
    query += """
        )
        SELECT
            ticker,
            date_trunc('month', score_date)::date AS month,
            AVG(momentum_z) AS momentum_z,
            AVG(quality_z) AS quality_z,
            AVG(value_z) AS value_z,
            AVG(lowvol_z) AS lowvol_z
        FROM deduped_factor_scores
        WHERE rn = 1
        GROUP BY ticker, date_trunc('month', score_date)
        ORDER BY month, ticker
    """

    df = _fetch_dataframe(conn, query, params, ["ticker", "month", *FEATURE_COLUMNS])
    # psycopg2 returns Postgres NUMERIC as decimal.Decimal — coerce to float64
    # at the boundary so downstream sklearn/pandas ops never see Decimal objects.
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def fetch_monthly_labels(
    conn,
    as_of_date: date,
    months_back: Optional[int] = None,
    horizon_trading_days: int = DEFAULT_HORIZON_TRADING_DAYS,
    maturity_calendar_days: Optional[int] = None,
) -> pd.DataFrame:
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

    Point-in-time integrity: filters to `horizon_trading_days` (default
    21) and excludes score_dates whose forward return window would not yet
    have matured as of `as_of_date` (`score_date <= as_of_date - maturity_days`),
    preventing look-ahead leakage during historical or walk-forward runs.

    Returns columns: ticker, month, forward_return_pct (monthly mean),
    outperform_label (0/1, recomputed at monthly grain).
    """
    if maturity_calendar_days is None:
        maturity_days = label_maturity_calendar_days(horizon_trading_days)
    else:
        if horizon_trading_days < 1:
            raise ValueError(f"horizon_trading_days must be >= 1, got {horizon_trading_days}")
        if maturity_calendar_days < 0:
            raise ValueError(f"maturity_calendar_days must be >= 0, got {maturity_calendar_days}")
        maturity_days = maturity_calendar_days

    label_cutoff_date = as_of_date - timedelta(days=maturity_days)

    query = """
        SELECT ticker, date_trunc('month', score_date)::date AS month,
               AVG(forward_return_pct) AS forward_return_pct
        FROM training_labels
        WHERE horizon_trading_days = %s
          AND score_date <= %s
    """
    params = [horizon_trading_days, label_cutoff_date]
    if months_back is not None:
        query += " AND score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])
    query += " GROUP BY ticker, date_trunc('month', score_date)"

    df = _fetch_dataframe(conn, query, params, ["ticker", "month", "forward_return_pct"])
    df["forward_return_pct"] = pd.to_numeric(df["forward_return_pct"], errors="coerce").astype(float)
    df = df[df["forward_return_pct"].notna()].copy()

    if not df.empty:
        # Defensive Python-side guard matching the SQL cutoff so immature
        # months can never pass through even under partial/mocked backends.
        coerced_months = df["month"].map(_coerce_date)
        valid_mask = coerced_months.map(lambda d: d is not None and d <= label_cutoff_date)
        df = df[valid_mask].copy()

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


def build_monthly_dataset(
    conn,
    as_of_date: date,
    months_back: Optional[int] = None,
    horizon_trading_days: int = DEFAULT_HORIZON_TRADING_DAYS,
    maturity_calendar_days: Optional[int] = None,
) -> pd.DataFrame:
    """Join monthly features + monthly labels on (ticker, month).
    Rows without a mature label (too recent relative to `as_of_date` —
    forward window hasn't concluded) are naturally dropped by the inner
    join; that's correct for TRAINING (can't train on an unknown or
    future-leaked outcome) while inference callers use
    fetch_monthly_features() directly.
    """
    features = fetch_monthly_features(conn, as_of_date, months_back)
    labels = fetch_monthly_labels(
        conn,
        as_of_date,
        months_back=months_back,
        horizon_trading_days=horizon_trading_days,
        maturity_calendar_days=maturity_calendar_days,
    )
    merged = features.merge(labels[["ticker", "month", "outperform_label"]], on=["ticker", "month"], how="inner")
    return merged
