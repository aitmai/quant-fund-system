"""
Sector-relative z-scoring (per your 2026-07-13 design call — DESIGN.md
itself doesn't specify universe-wide vs. sector-relative; sector-relative
was chosen since comparing Quality within Tech to Tech is more meaningful
than comparing it to Utilities).

Composite factors (quality_z, value_z) are built by z-scoring each raw
sub-metric WITHIN SECTOR independently, then averaging a ticker's
available sub-z-scores — "available" meaning whichever sub-metrics that
ticker actually has data for, not requiring all of them. A ticker with
2 of 3 quality inputs still gets a quality_z built from those 2, not a
NULL.

OUTLIER HANDLING (added 2026-12; DESIGN.md is silent on this, flagged
here per CLAUDE.md): raw values are winsorized within each sector before
the mean/std z-score is taken. Sector groups are small (roughly 20-80
S&P 500 names each), and the raw inputs have fat tails that come from
the data, not the business: ROE on a near-zero equity base, EV/EBITDA on
near-zero EBITDA, momentum through a buyout spike. A single such value
inflates the sector's standard deviation and squashes every other
ticker toward z=0. In a 25-name sector, one 900% ROE pushes the 24 normal
names into the range -0.25..-0.15 when they should span -1.6..+1.6. Stage
3 compares z-scores ACROSS sectors, so that one bad point silently mutes a
whole sector's signal.

The clip bounds are median +/- WINSOR_ROBUST_Z * robust_sigma, with
robust_sigma from the median absolute deviation (MAD * 1.4826 is a
consistent estimator of sigma for normal data). An outlier can't inflate
the median or the MAD the way it inflates the mean and std. That matters
because percentile clipping (e.g. 1st/99th) does almost nothing at
n=25: the 99th percentile sits between the two largest values. When MAD
is 0 (more than half the group shares one value), the mean absolute
deviation from the median * 1.2533 is used instead (Iglewicz & Hoaglin's
fallback for the modified z-score). If both are 0, the group has no
dispersion and is left alone.

Winsorizing never reorders tickers (it's monotone), so rankings are
preserved. The output is still an ordinary mean-0/std-1 z-score of the
clipped values, and the clipped tickers stay in at the boundary rather
than being dropped. Set WINSOR_ROBUST_Z = None to turn this off.
"""

from typing import Dict, List, Optional

import pandas as pd

# Clip raw values beyond this many robust standard deviations from the
# sector median. 3.0 leaves normally distributed data essentially untouched
# (about 0.3% of points lie beyond 3 sigma) while bounding any single
# outlier's influence on the sector's mean and std.
WINSOR_ROBUST_Z: Optional[float] = 3.0

_MAD_TO_SIGMA = 1.4826  # 1 / Phi^-1(0.75)
_MEAN_AD_TO_SIGMA = 1.2533  # sqrt(pi / 2)


def winsorize_robust(values: pd.Series, robust_z: Optional[float] = WINSOR_ROBUST_Z) -> pd.Series:
    """Clip `values` to median +/- robust_z * robust_sigma (see module
    docstring). Returns the input unchanged when robust_z is None, when
    there are fewer than 3 values (too few to call any of them an
    outlier), or when the group has no dispersion at all."""
    if robust_z is None or len(values) < 3:
        return values
    median = values.median()
    abs_dev = (values - median).abs()
    sigma = abs_dev.median() * _MAD_TO_SIGMA
    if sigma == 0:
        sigma = abs_dev.mean() * _MEAN_AD_TO_SIGMA
    if pd.isna(sigma) or sigma == 0:
        return values
    return values.clip(lower=median - robust_z * sigma, upper=median + robust_z * sigma)


def sector_zscore(raw: Dict[str, float], sector_map: Dict[str, str]) -> Dict[str, float]:
    """z-score of `raw` values, computed WITHIN each sector group
    (sector_map: {ticker: sector}) rather than across the whole universe.

    A sector group with fewer than 2 tickers having a raw value can't be
    meaningfully z-scored (no dispersion to measure against) — those
    tickers are simply absent from the returned dict, same "absent means
    missing, not zero" convention as quality_value.py.

    Each sector's raw values are winsorized (winsorize_robust) before the
    z-score is taken, so one extreme value can't flatten its peers.
    """
    if not raw:
        return {}

    df = pd.DataFrame(
        [{"ticker": t, "raw": v, "sector": sector_map.get(t, "Unknown")} for t, v in raw.items()]
    )

    def _zscore_group(group: pd.Series) -> pd.Series:
        group = winsorize_robust(group)
        std = group.std(ddof=1)
        if pd.isna(std) or len(group) < 2:
            return pd.Series([None] * len(group), index=group.index)
        if std == 0:
            # No dispersion within the sector — every ticker is
            # identical to its peers, which fairly means z=0, not "can't
            # compute" (unlike the n<2 case above, this IS a real result).
            return pd.Series([0.0] * len(group), index=group.index)
        return (group - group.mean()) / std

    df["z"] = df.groupby("sector")["raw"].transform(_zscore_group)
    return {row["ticker"]: row["z"] for _, row in df.iterrows() if pd.notna(row["z"])}


def average_available_zscores(sub_zscore_dicts: List[Dict[str, float]]) -> Dict[str, float]:
    """Averages a ticker's available sub-metric z-scores — only over the
    ones that exist for that ticker, not requiring all of them. A ticker
    absent from every sub-dict is simply absent from the result (that
    factor is NULL for them), not defaulted to 0 — an imputed neutral
    score would tell Stage 3's model "this ticker is average" when the
    truth is "we don't know," which is a materially different signal."""
    totals: Dict[str, float] = {}
    counts: Dict[str, int] = {}

    for sub_dict in sub_zscore_dicts:
        for ticker, z in sub_dict.items():
            totals[ticker] = totals.get(ticker, 0.0) + z
            counts[ticker] = counts.get(ticker, 0) + 1

    return {ticker: totals[ticker] / counts[ticker] for ticker in totals}
