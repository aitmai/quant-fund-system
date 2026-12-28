"""
Quality and value raw sub-metrics (DESIGN.md §3 Stage 2).

Quality inputs are ROE, margin stability, and debt/equity. Margin stability
is the trailing-4Q stdev of operating margin (`fundamentals.margin_stability`,
computed at EDGAR ingestion). For rows ingested before migration 006 or from
providers without revenue history, `earnings_variance` (trailing-4Q EPS
stdev) is kept as a fallback stability proxy. The two are separate
sub-metrics because their units differ (unitless margin vs dollars of EPS);
z-scoring pools compatible units only.

Sign convention: every raw sub-metric is oriented so HIGHER = better,
matching momentum/low-vol's convention (see momentum_lowvol.py) — z-scoring
a mix of "higher is better" and "lower is better" columns without
normalizing first would silently invert half the factor's meaning.
  - ROE: already higher-is-better, used as-is.
  - debt_equity: lower is better (less leverage) -> negated.
  - margin_stability / earnings_variance: lower is better -> negated.
  - fcf_yield: already higher-is-better, used as-is.
  - ev_ebitda: lower is better (cheaper valuation) -> negated.

Missing sub-metrics are tracked per ticker, per factor — a ticker missing
ONE input still gets a quality score built from whichever inputs it has
(zscore.py averages only the available sub-z-scores), but a ticker missing
ALL inputs gets NULL for that factor entirely. Counting is the caller's job
(run_factor_scoring.py) since it needs the full active-universe denominator.
"""

from typing import Dict, Tuple

import pandas as pd

# Sub-metric raw-value dict names, kept consistent with zscore.py's
# expected input shape: {sub_metric_name: {ticker: raw_value}}
# margin_stability and earnings_stability are SEPARATE sub-metrics (not one
# mixed column): margin stdev is unitless, EPS stdev is in dollars — pooling
# them before z-scoring would rank tickers on incompatible units. Each is
# z-scored within its own cohort; a ticker contributes exactly one of them.
QUALITY_SUB_METRICS = ("roe", "debt_equity_inv", "earnings_stability", "margin_stability")
VALUE_SUB_METRICS = ("fcf_yield", "ev_ebitda_inv")


def compute_quality_value_raw(fundamentals_panel: pd.DataFrame) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Returns (quality_sub_raw, value_sub_raw), each shaped
    {sub_metric_name: {ticker: raw_value}} — NaN/None values are simply
    absent from the inner dict (not stored as NaN), so downstream code
    can tell "missing" from "zero" without a second check."""
    quality_sub_raw: Dict[str, Dict[str, float]] = {name: {} for name in QUALITY_SUB_METRICS}
    value_sub_raw: Dict[str, Dict[str, float]] = {name: {} for name in VALUE_SUB_METRICS}

    if fundamentals_panel.empty:
        return quality_sub_raw, value_sub_raw

    for _, row in fundamentals_panel.iterrows():
        ticker = row["ticker"]

        if pd.notna(row["roe"]):
            quality_sub_raw["roe"][ticker] = float(row["roe"])
        if pd.notna(row["debt_equity"]):
            quality_sub_raw["debt_equity_inv"][ticker] = -float(row["debt_equity"])
        # DESIGN.md's actual Quality input is margin stability; prefer it
        # when ingestion supplied it, fall back to the EPS proxy for rows
        # ingested before migration 006 / providers without revenue data.
        margin_stability = row.get("margin_stability")
        if pd.notna(margin_stability):
            quality_sub_raw["margin_stability"][ticker] = -float(margin_stability)
        elif pd.notna(row["earnings_variance"]):
            quality_sub_raw["earnings_stability"][ticker] = -float(row["earnings_variance"])

        if pd.notna(row["fcf_yield"]):
            value_sub_raw["fcf_yield"][ticker] = float(row["fcf_yield"])
        if pd.notna(row["ev_ebitda"]):
            value_sub_raw["ev_ebitda_inv"][ticker] = -float(row["ev_ebitda"])

    return quality_sub_raw, value_sub_raw
