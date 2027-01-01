"""Shared causal features and monthly walk-forward ranking for daily runs and backtests.

No live model, label, or factor tables are consulted. Input rows contain
session dates in exchange time, as dates without a time component.
"""
from datetime import timedelta

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import InputError
from src.scoring.monthly_features import FEATURE_COLUMNS, MONTHLY_TOP_DECILE_THRESHOLD
from src.scoring.momentum_lowvol import (
    LOWVOL_WINDOW_TRADING_DAYS, MOMENTUM_LOOKBACK_TRADING_DAYS, MOMENTUM_SKIP_TRADING_DAYS,
)

HORIZON = 21
WINDOW_MONTHS = 36
MIN_MONTHS = 12
MODEL_VERSION = "walk-forward-logreg-v2"


def sessions(first, end):
    cal = xcals.get_calendar("XNYS", start=first - timedelta(days=15), end=end + timedelta(days=10))
    return cal.sessions_in_range(first, end)


def sector_scores(values, groups):
    """Same sample z-score and zero-dispersion rule as sector_zscore, by day."""
    by_group = values.groupby(groups)
    std = by_group.transform("std")
    return ((values - by_group.transform("mean")) / std).mask(std.eq(0) & values.notna(), 0.0)


def daily_factors(bars, filings, calendar, price_only=False):
    # Windows use the complete session grid. No filling across missing prices.
    px = bars.pivot(index="day", columns="ticker", values="adjusted").reindex(calendar)
    px = px.astype(float).where(lambda x: x > 0)
    px.index.name = "day"
    z = bars.sort_values(["day", "ticker"]).reset_index(drop=True).copy()
    index = pd.MultiIndex.from_frame(z[["day", "ticker"]])

    def align(frame):
        return pd.Series(frame.stack(future_stack=True).reindex(index).to_numpy(), index=z.index)

    groups = [z.day, z.sector.fillna("Unknown")]
    eligible_close = align(px).notna()
    mom = px.shift(MOMENTUM_SKIP_TRADING_DAYS) / px.shift(MOMENTUM_LOOKBACK_TRADING_DAYS) - 1
    # A rolling reduction can accumulate rounding error from before its window.
    # Compute each window independently so date-range and single-day runs agree.
    vol = px.pct_change(fill_method=None).rolling(LOWVOL_WINDOW_TRADING_DAYS).apply(
        lambda x: np.std(x, ddof=1), raw=True
    )
    z["momentum_z"] = sector_scores(align(mom).where(eligible_close), groups)
    z["lowvol_z"] = sector_scores(-align(vol), groups)
    ma = px.rolling(20).mean()
    z["above_ma20"] = align(px - ma) > 0
    z["quality_z"] = z["value_z"] = np.nan
    if not price_only and not filings.empty:
        # Date-only disclosures could have arrived after the close. Require an
        # earlier filing day. The legacy provider sometimes uses a placeholder
        # equal to period end: those rows have no trustworthy publication date.
        reports = filings[filings.filed > filings.period].sort_values(["filed", "period"])
        if not reports.empty:
            fundamentals = pd.merge_asof(
                z[["ticker", "day"]], reports, left_on="day", right_on="filed",
                by="ticker", allow_exact_matches=False,
            )
            def composite(items):
                scores = [sector_scores(fundamentals[k].astype(float).where(eligible_close) * sign, groups)
                          for k, sign in items]
                return pd.concat(scores, axis=1).mean(axis=1)

            z["quality_z"] = composite([("roe", 1), ("debt_equity", -1), ("earnings_variance", -1)])
            z["value_z"] = composite([("fcf_yield", 1), ("ev_ebitda", -1)])
    # Never score a stale or missing closing quote, even with known fundamentals.
    z.loc[~eligible_close, FEATURE_COLUMNS] = np.nan
    return z, px


def rank_history(bars, filings, calendar, first_signal, price_only=False, *, fitted=None):
    """Train only on completed months whose last 21-day label has matured.

    Full-month averages are used for training. The score for session S
    includes only observations from the start of S's month through S.
    """
    daily, px = daily_factors(bars, filings, calendar, price_only)
    columns = ["momentum_z", "lowvol_z"] if price_only else FEATURE_COLUMNS
    daily["month"] = daily.day.dt.to_period("M")
    daily["probability"] = np.nan
    daily["label_end"] = pd.NaT
    daily["model_ref"] = None
    daily["available"] = 0
    weights = {}
    # Exclude days lacking every factor from ranking and from the peer set.
    known = daily[columns].notna().any(axis=1)
    useful = daily.loc[known]
    groups = useful.groupby(["ticker", "month"])[columns]
    month_to_date = groups.cumsum().groupby([useful.ticker, useful.month]).ffill()
    counts = useful[columns].notna().groupby([useful.ticker, useful.month]).cumsum()
    month_to_date = month_to_date / counts.replace(0, np.nan)
    full_features = groups.mean()
    months = calendar.to_period("M")
    for month in months[calendar >= first_signal].unique():
        # Fit before the first session of this month. Slice *before*
        # calculating forward returns, so later prices cannot enter training.
        past = px.loc[months < month]
        if len(past) <= HORIZON:
            continue
        last_mature = past.index[-HORIZON - 1]
        # A partially labelled month would overweight its early sessions.
        mature_month = last_mature.to_period("M")
        next_session = past.index[-HORIZON]
        if next_session.to_period("M") == mature_month:
            mature_month -= 1
        complete = calendar[(months <= mature_month) & (months >= month - WINDOW_MONTHS)]
        if complete.empty:
            continue
        end_of_labels = past.index[past.index.get_loc(complete[-1]) + HORIZON]
        forward = (past.shift(-HORIZON) / past - 1).loc[complete]
        avg_return = forward.groupby(complete.to_period("M")).mean()
        avg_return.index.name = "month"
        returns = avg_return.stack(future_stack=True).dropna().rename("ret")
        training = full_features.loc[full_features.index.get_level_values("month") <= mature_month]
        data = training.join(returns, how="inner")
        if data.index.get_level_values("month").nunique() < MIN_MONTHS:
            continue
        percentiles = data.groupby(level="month").ret.rank(pct=True)
        y = (percentiles >= MONTHLY_TOP_DECILE_THRESHOLD).astype(int)
        if y.nunique() < 2:
            continue
        selected = useful.index[(useful.month == month) & (useful.day >= first_signal)]
        if selected.empty:
            continue
        available = [k for k in columns if data[k].notna().any()]
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=1000))
        model.fit(data[available], y)
        eligible = selected[daily.loc[selected, available].notna().any(axis=1)]
        current = month_to_date.loc[eligible, available].dropna(how="all")
        if current.empty:
            continue
        probabilities = model.predict_proba(current)[:, 1]
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise InputError("Invalid model probability.")
        version = f"{MODEL_VERSION}-{'price' if price_only else 'all'}-{month}"
        weights[version] = dict(zip(available, model[-1].coef_[0].tolist(), strict=True))
        if fitted is not None:
            months_used = data.index.get_level_values("month")
            fitted[version] = (model, len(data), months_used.min().start_time.date(),
                               months_used.max().start_time.date(), end_of_labels.date())
        daily.loc[current.index, "available"] = current.notna().sum(axis=1)
        # Ignore BLAS rounding differences between batch and single-session prediction.
        daily.loc[current.index, "probability"] = probabilities.round(12)
        daily.loc[current.index, "label_end"] = end_of_labels
        daily.loc[current.index, "model_ref"] = version
    # The input is sorted by date then symbol. Equal scores use symbol order.
    daily["pick_rank"] = daily.groupby("day").probability.rank(ascending=False, method="first")
    result = daily[daily.day >= first_signal].copy()
    result.attrs["weights"] = weights
    validate_cutoffs(result)
    return result


def validate_cutoffs(signals):
    ranked = signals[signals.pick_rank.notna()]
    month_start = ranked.day.dt.to_period("M").dt.start_time
    if ranked.label_end.isna().any() or (ranked.label_end >= month_start).any():
        raise InputError("The training cutoff is missing or too late for this ranking.")
