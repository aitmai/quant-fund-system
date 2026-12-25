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

The feature set is the 4 base factors (momentum_z, quality_z, value_z,
lowvol_z, averaged from weekly factor_scores rows) PLUS 26 candidate
features ported from scripts/feature_experiment.py (price-derived,
fundamentals-derived and size), computed from raw daily prices and
fundamentals_raw and sector-z-scored per month.
"""

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.scoring.candidate_features import (
    ALL_CANDIDATES,
    add_size,
    fundamental_candidates,
    price_candidates,
    zscore_candidates,
)

FEATURE_COLUMNS = ["momentum_z", "quality_z", "value_z", "lowvol_z"] + [c + "_z" for c in ALL_CANDIDATES]

# Calendar days of price history fetched before the earliest month snapshot
# so the 252-trading-day windows in candidate_features can be computed.
# Needs ~504 trading days: max_drawdown_252 nests a rolling(252, min_periods=200)
# inside a drawdown built from a rolling(252, min_periods=200) max, so the
# drawdown values inside the trailing 252-day window each need their own full
# 252-day history to match a full-history computation. 800 calendar days is
# ~550 trading days — enough with margin (verified against the experiment panel).
CANDIDATE_PRICE_LOOKBACK_DAYS = 800

# Matches src/scoring/compute_labels.py's TOP_DECILE_THRESHOLD default —
# kept as a separate constant (not imported) because this module governs
# the MONTHLY label recomputation, a deliberately different grain than
# compute_labels.py's weekly one; the two are conceptually related but
# not the same computation, so an independent constant avoids implying
# a tighter coupling than actually exists.
MONTHLY_TOP_DECILE_THRESHOLD = 0.90


def fetch_candidate_price_history(conn, start_date: date, end_date: date) -> pd.DataFrame:
    """Daily OHLCV bars for the whole universe over [start_date, end_date],
    used to compute the 14 price-derived candidate features."""
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, date, open, high, low, close, volume, adj_close
                FROM price_history
                WHERE date >= %s AND date <= %s
                ORDER BY ticker, date ASC
                """,
                (start_date, end_date),
            )
            rows = cur.fetchall()
    df = pd.DataFrame(
        rows,
        columns=["ticker", "date", "open", "high", "low", "close", "volume", "adj_close"],
    )
    # psycopg2 returns Postgres NUMERIC as decimal.Decimal, which lands in
    # pandas as an object-dtype column. Cast to float64 immediately at
    # this boundary — letting Decimal propagate into numpy/pandas
    # reductions (std, mean, etc. in candidate_features.py / zscore.py)
    # raises "unsupported operand type(s) for -: 'float' and 'decimal.Decimal'".
    for col in ("open", "high", "low", "close", "volume", "adj_close"):
        df[col] = df[col].astype(float)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_fundamentals_raw(conn, as_of_date: date) -> pd.DataFrame:
    """Raw XBRL facts history for the whole universe, point-in-time at
    report_date <= as_of_date — used for the 11 fundamentals candidate
    features and `shares` (for `size`)."""
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, report_date, net_income, equity, liabilities, cash,
                       operating_income, depreciation, interest_expense, income_tax,
                       operating_cash_flow, capex, eps, revenue, shares
                FROM fundamentals_raw
                WHERE report_date <= %s
                ORDER BY ticker, report_date ASC
                """,
                (as_of_date,),
            )
            rows = cur.fetchall()
    numeric_cols = [
        "net_income",
        "equity",
        "liabilities",
        "cash",
        "operating_income",
        "depreciation",
        "interest_expense",
        "income_tax",
        "operating_cash_flow",
        "capex",
        "eps",
        "revenue",
        "shares",
    ]
    df = pd.DataFrame(rows, columns=["ticker", "report_date"] + numeric_cols)
    # See fetch_candidate_price_history above for why Decimal -> float here.
    for col in numeric_cols:
        df[col] = df[col].astype(float)
    df["report_date"] = pd.to_datetime(df["report_date"])
    return df


def fetch_sector_map(conn) -> dict:
    """{ticker: sector} for every universe row; NULL sector falls into the
    literal "Unknown" bucket so those tickers still get scored."""
    with conn:
        with conn.cursor() as cur:
            cur.execute("SELECT ticker, sector FROM universe")
            rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=["ticker", "sector"])
    df["sector"] = df["sector"].fillna("Unknown")
    return dict(zip(df["ticker"], df["sector"]))


def fetch_monthly_features(conn, as_of_date: date, months_back: Optional[int] = None) -> pd.DataFrame:
    """Build one row per (ticker, month) of the 30-feature set: the four
    base factors are the mean of each factor's weekly factor_scores
    z-scores within that month (months up to and including as_of_date's
    month); the 26 candidate features are computed from raw daily prices
    and fundamentals_raw at each month's last trading day and
    sector-z-scored within the month.

    months_back, if given, limits to the trailing N months (a rolling
    window) — pass None for all available history (used by inference,
    which only needs the single most recent month; the training script
    applies its own 36-month trim on top of whatever this returns).

    Returns columns: ticker, month (first-of-month date), then
    FEATURE_COLUMNS (momentum_z, quality_z, value_z, lowvol_z + the 26
    candidate `_z` columns) — one row per (ticker, month).
    """
    query = """
        SELECT
            ticker,
            date_trunc('month', score_date)::date AS month,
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
    base = pd.DataFrame(rows, columns=colnames)
    if base.empty:
        return base

    months = sorted(base["month"].dropna().unique())
    start_date = (pd.Timestamp(min(months)) - pd.Timedelta(days=CANDIDATE_PRICE_LOOKBACK_DAYS)).date()
    prices = fetch_candidate_price_history(conn, start_date, as_of_date)

    snapshot_dates = []
    if not prices.empty:
        dates = pd.Series(sorted(prices["date"].unique()))
        per_month_max = dates.groupby(dates.dt.to_period("M")).max()
        month_periods = pd.to_datetime(pd.Series(months)).dt.to_period("M")
        snapshot_dates = sorted(per_month_max.reindex(month_periods).dropna().unique())

    if snapshot_dates:
        pc = price_candidates(prices, snapshot_dates)
        raw = fetch_fundamentals_raw(conn, as_of_date)
        if raw.empty:
            panel = pc.copy()
            panel["shares"] = np.nan
        else:
            fc = fundamental_candidates(raw, snapshot_dates)
            panel = pc.merge(fc, on=["month", "ticker"], how="outer")
        panel = add_size(panel)
        panel = zscore_candidates(panel, fetch_sector_map(conn))

        # Snap each month-end snapshot date back to the base frame's
        # first-of-month datetime.date key so the merge matches.
        period_to_month = {pd.Timestamp(m).to_period("M"): m for m in months}
        panel["month"] = pd.to_datetime(panel["month"]).dt.to_period("M").map(period_to_month)
        panel = panel.dropna(subset=["month"])

        base = base.merge(
            panel[["ticker", "month"] + [c + "_z" for c in ALL_CANDIDATES]],
            on=["ticker", "month"],
            how="left",
        )

    for c in ALL_CANDIDATES:
        if c + "_z" not in base.columns:
            base[c + "_z"] = np.nan
    return base[["ticker", "month"] + FEATURE_COLUMNS]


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
