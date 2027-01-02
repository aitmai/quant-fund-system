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

Point-in-time rules for training rows (DESIGN.md §8.2):

  1. A month's features average every weekly score in that month, so they
     are only fully known on the month's LAST score_date. The label must be
     the forward return measured from that date. Averaging the forward
     returns of every week would let week-4 features (e.g. 60-day
     volatility) describe days inside week-1's label window.
  2. A label is only usable as of `as_of_date` if its forward window had
     ENDED by then. Filtering on score_date (when the window starts) would
     let a backdated training run learn from prices that did not exist yet.

FEATURE_COLUMNS defines both the feature set AND their order — the
trained model's coefficients are positional, so this list's order must
stay stable across training and inference. Change it only by retraining
immediately after.
"""

from datetime import date
from typing import Optional

import pandas as pd

from src.scoring.compute_labels import HORIZON_TRADING_DAYS

FEATURE_COLUMNS = ["momentum_z", "quality_z", "value_z", "lowvol_z"]

# Matches src/scoring/compute_labels.py's TOP_DECILE_THRESHOLD default —
# kept as a separate constant (not imported) because this module governs
# the MONTHLY label recomputation, a deliberately different grain than
# compute_labels.py's weekly one; the two are conceptually related but
# not the same computation, so an independent constant avoids implying
# a tighter coupling than actually exists.
MONTHLY_TOP_DECILE_THRESHOLD = 0.90


def fetch_monthly_features(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Aggregate factor_scores into one row per (ticker, month): the mean
    of each factor's weekly z-scores within that month, for months up to
    and including as_of_date's month.

    months_back, if given, limits to the trailing N months (a rolling
    window) — pass None for all available history (used by inference,
    which only needs the single most recent month; the training script
    applies its own 36-month trim on top of whatever this returns).

    Returns columns: ticker, month (first-of-month date), feature_date
    (the latest score_date in the average), momentum_z, quality_z,
    value_z, lowvol_z — one row per (ticker, month).
    """
    query = """
        SELECT
            ticker,
            date_trunc('month', score_date)::date AS month,
            MAX(score_date) AS feature_date,
            AVG(momentum_z) AS momentum_z,
            AVG(quality_z) AS quality_z,
            AVG(value_z) AS value_z,
            AVG(lowvol_z) AS lowvol_z
        FROM factor_scores
        WHERE score_date <= %s
    """
    params = [as_of_date]
    if months_back is not None:
        query += " AND score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])
    query += " GROUP BY ticker, date_trunc('month', score_date) ORDER BY month, ticker"

    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        colnames = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=colnames)


def fetch_closed_labels(
    conn, as_of_date: date, months_back: Optional[int] = None, horizon: int = HORIZON_TRADING_DAYS
) -> pd.DataFrame:
    """Weekly labels whose forward window had ended by as_of_date.

    A label runs `horizon` rows forward in the ticker's own price series
    (see compute_labels._forward_return_for_ticker), so it has ended only
    if score_date is earlier than the first of the ticker's last `horizon`
    price dates on or before as_of_date. Tickers with fewer than `horizon`
    price rows have no ended window at all.

    Returns columns: ticker, score_date, forward_return_pct.
    """
    query = """
        WITH recent AS (
            SELECT ticker, date,
                   ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rows_back
            FROM price_history
            WHERE date <= %s
        ),
        cutoff AS (
            SELECT ticker, date AS first_open_score_date
            FROM recent
            WHERE rows_back = %s
        )
        SELECT tl.ticker, tl.score_date, tl.forward_return_pct
        FROM training_labels tl
        JOIN cutoff c ON c.ticker = tl.ticker
        WHERE tl.horizon_trading_days = %s
          AND tl.score_date < c.first_open_score_date
    """
    params = [as_of_date, horizon, horizon]
    if months_back is not None:
        query += " AND tl.score_date >= (date_trunc('month', %s::date) - make_interval(months => %s))"
        params.extend([as_of_date, months_back])

    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
        colnames = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=colnames)


def label_monthly_features(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Give each (ticker, month) feature row the forward return that starts
    on its feature_date, then mark the top decile within each month.

    A row whose own window has not ended is dropped. It never falls back to
    an earlier week's label, because that window starts before some of the
    data in the features.
    """
    merged = features.merge(
        labels.rename(columns={"score_date": "feature_date"}),
        on=["ticker", "feature_date"],
        how="inner",
    )
    merged["forward_return_pct"] = merged["forward_return_pct"].astype(float)
    merged = merged.dropna(subset=["forward_return_pct"])

    # Cross-sectional top-decile rank WITHIN each month, across tickers.
    merged["outperform_label"] = (
        merged.groupby("month")["forward_return_pct"]
        .rank(pct=True, method="average")
        .ge(MONTHLY_TOP_DECILE_THRESHOLD)
        .astype(int)
    )
    return merged


def build_monthly_dataset(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Point-in-time training set: one row per (ticker, month) whose label
    was already known on as_of_date. Recent months are left out until their
    forward window ends. Inference has no label to wait for and calls
    fetch_monthly_features() directly.
    """
    features = fetch_monthly_features(conn, as_of_date, months_back)
    labels = fetch_closed_labels(conn, as_of_date, months_back)
    if features.empty or labels.empty:
        return features.iloc[0:0].assign(forward_return_pct=[], outperform_label=[])
    return label_monthly_features(features, labels)
