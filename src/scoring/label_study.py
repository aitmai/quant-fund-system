"""
Label study: does the Stage 3 label teach the model anything besides
"buy volatile stocks"? (DESIGN.md §3 Stage 3.) Research only: nothing in the
live pipeline imports this module, and it writes nothing to the database.

EXPLORATORY. A rough version was run before this file existed, on data up to
December 2026. It suggested that a volatility-adjusted label removes the
tilt to volatile stocks, and the extra return with it. The definitions below
were committed before this version was run, and no other label was tried in it.

THE TWO LABELS. Both mark the top 10% of stocks on each score date.
  current   21-trading-day forward return.
  adjusted  (21-trading-day forward return - that date's median forward
            return across stocks) / the stock's trailing 60-day daily
            volatility, known on the score date.

RULES FIXED IN ADVANCE
  - One score date per month: the last trading day. Production averages
    weekly scores, which lets a month's features overlap its own label.
  - Features are momentum_z and lowvol_z from the production functions.
    Quality and value need point-in-time filings and are left out.
  - The model is production's: median imputer, scaler, logistic regression,
    on the trailing 36 months. A month is trained on only if its 21-day
    window had closed by the test date.
  - Each test month buys an equal-weighted 10% of stocks by score. Four
    scores are compared on the same months: the model on each label, plain
    60-day volatility, and volatility relative to sector (the form the
    model sees).
  - Returns are measured against the average of all eligible stocks:
      raw         mean return of the picks, minus the average stock
      beta-adj    intercept from regressing that series on SPY's return
      vol-adj     mean of (return - median) / (volatility * sqrt(21)) over
                  the picks, minus the same for all stocks
  - Cost: 10 bps a side (top of DESIGN.md §8.2's 5-10 range), so each newly
    bought name is charged 20 bps for its round trip.
  - Standard errors are Newey-West with one lag.
  - HEADLINE: the adjusted label's beta-adjusted return after costs, with
    stocks counted only from the day they joined the index.
  - Data stops at 2024-12-31. DESIGN.md §8.7 reserves the latest 1-2 years.

ADDED AFTER SEEING THE FIRST RESULTS, as diagnostics only: the overlap with
the calmest 10% of stocks, and the month-by-month difference between labels.

LIMIT: companies that have left the index are still missing, so survivorship
bias remains even in the headline result.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring.momentum_lowvol import MOMENTUM_MIN_ROWS, compute_momentum_and_lowvol
from src.scoring.zscore import sector_zscore

HORIZON = 21
TRAIN_MONTHS = 36
TOP_FRACTION = 0.10
COST_PER_SIDE = 0.0010
FEATURES = ["momentum_z", "lowvol_z"]
SCORES = {
    "current": "Model, current label",
    "adjusted": "Model, adjusted label",
    "volatility": "Plain volatility",
    "sector_volatility": "Volatility within sector",
}


def top_decile(values: pd.Series) -> pd.Series:
    """True for the top 10%, by the same percentile rule as compute_labels.py."""
    return values.rank(pct=True) >= 1 - TOP_FRACTION


def build_panel(prices: pd.DataFrame, sectors: Dict[str, str], joined: Optional[Dict] = None) -> pd.DataFrame:
    """One row per (month-end score date, stock) with features, 21-day outcome
    and both labels. `prices` is adjusted closes, date x ticker. With `joined`
    ({ticker: date}), a stock is eligible only from the day it joined, and
    sector z-scores and medians use eligible stocks only."""
    month_ends = pd.Series(range(len(prices)), index=prices.index).groupby(prices.index.to_period("M")).last()
    months = []
    for row in month_ends:
        if row < MOMENTUM_MIN_ROWS - 1:
            continue
        day = prices.index[row]
        eligible = [t for t in prices.columns if pd.notna(prices.at[day, t])]
        if joined is not None:
            eligible = [t for t in eligible if pd.notna(joined.get(t)) and joined[t] <= day]
        history = prices[eligible].iloc[row + 1 - MOMENTUM_MIN_ROWS: row + 1]
        long = history.rename_axis(index="date", columns="ticker").stack().rename("price").reset_index()
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(long)
        month = pd.DataFrame({
            "momentum_z": pd.Series(sector_zscore(momentum, sectors), dtype=float),
            "lowvol_z": pd.Series(sector_zscore(lowvol, sectors), dtype=float),
            "volatility": -pd.Series(lowvol, dtype=float),
        }).dropna(subset=["volatility", "lowvol_z"])
        month = month[month["volatility"] > 0]
        end = row + HORIZON
        month["forward_return"] = prices.iloc[end] / prices.iloc[row] - 1 if end < len(prices) else np.nan
        months.append(month.rename_axis("ticker").reset_index().assign(date=day, row=row))

    panel = pd.concat(months, ignore_index=True)
    median = panel.groupby("date")["forward_return"].transform("median")
    panel["adjusted_return"] = (panel["forward_return"] - median) / panel["volatility"]
    panel["label_current"] = panel.groupby("date")["forward_return"].transform(top_decile).astype(int)
    panel["label_adjusted"] = panel.groupby("date")["adjusted_return"].transform(top_decile).astype(int)
    return panel


def build_model() -> Pipeline:
    """Same steps as scripts/train_ml_ranking_model.py."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def walk_forward_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample scores for every month with 36 closed training months."""
    known = panel.dropna(subset=["forward_return"])
    rows_by_date = known.groupby("date")["row"].first()
    tested = []
    for date, row in rows_by_date.items():
        train_dates = rows_by_date.index[rows_by_date + HORIZON <= row][-TRAIN_MONTHS:]
        if len(train_dates) < TRAIN_MONTHS:
            continue
        train = known[known["date"].isin(train_dates)]
        test = known[known["date"] == date].copy()
        for label in ("current", "adjusted"):
            model = build_model().fit(train[FEATURES], train[f"label_{label}"])
            test[label] = model.predict_proba(test[FEATURES])[:, 1]
        test["sector_volatility"] = -test["lowvol_z"]
        tested.append(test)
    if not tested:
        raise ValueError(f"need more than {TRAIN_MONTHS} months with closed {HORIZON}-day windows")
    return pd.concat(tested, ignore_index=True)


def monthly_results(scored: pd.DataFrame, score: str) -> pd.DataFrame:
    """One row per test month for the top 10% of stocks by `score`."""
    results, held = [], set()
    for date, month in scored.groupby("date"):
        picks = month[top_decile(month[score])]
        is_new = ~picks["ticker"].isin(held)
        held = set(picks["ticker"])
        scale = np.sqrt(HORIZON) * month["volatility"]
        vol_units = month["adjusted_return"] / np.sqrt(HORIZON)
        cost = is_new * 2 * COST_PER_SIDE
        overlap = {
            f"overlap_{v}": picks["ticker"].isin(month.loc[top_decile(month[v]), "ticker"]).mean()
            for v in ("volatility", "sector_volatility")
        }
        results.append({
            "date": date,
            "raw": picks["forward_return"].mean() - month["forward_return"].mean(),
            "vol_adj": vol_units[picks.index].mean() - vol_units.mean(),
            "cost": cost.mean(),
            "vol_cost": (cost / scale[picks.index]).mean(),
            "turnover": is_new.mean(),
            "overlap_calmest": picks["ticker"].isin(month.loc[top_decile(-month["volatility"]), "ticker"]).mean(),
            **overlap,
        })
    return pd.DataFrame(results).set_index("date")


def mean_and_error(series, market=None):
    """Mean of a monthly series, or its intercept against `market`, with a
    Newey-West (one lag) standard error."""
    y = np.asarray(series, dtype=float)
    x = np.ones((len(y), 1)) if market is None else np.column_stack([np.ones(len(y)), market])
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ x.T @ y
    scores = x * (y - x @ beta)[:, None]
    lagged = scores[1:].T @ scores[:-1]
    covariance = inverse @ (scores.T @ scores + 0.5 * (lagged + lagged.T)) @ inverse
    return float(beta[0]), float(np.sqrt(covariance[0, 0]))


def summarise(scored: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """The study's results table. Each measure is a (mean, standard error) pair;
    returns are fractions a month, vol-adjusted ones are in volatility units."""
    monthly = {score: monthly_results(scored, score) for score in SCORES}
    table = {}
    for score, m in monthly.items():
        spy = market.reindex(m.index)
        table[SCORES[score]] = {
            "raw": mean_and_error(m["raw"]),
            "raw_net": mean_and_error(m["raw"] - m["cost"]),
            "beta_adj": mean_and_error(m["raw"], spy),
            "beta_adj_net": mean_and_error(m["raw"] - m["cost"], spy),
            "vol_adj": mean_and_error(m["vol_adj"]),
            "vol_adj_net": mean_and_error(m["vol_adj"] - m["vol_cost"]),
            "turnover": m["turnover"].iloc[1:].mean(),
            "overlap_volatility": m["overlap_volatility"].mean(),
            "overlap_sector_volatility": m["overlap_sector_volatility"].mean(),
            "overlap_calmest": m["overlap_calmest"].mean(),
        }
    return pd.DataFrame(table).T


def label_difference(scored: pd.DataFrame, market: pd.Series):
    """Adjusted minus current label, month by month: beta-adjusted, after costs."""
    adjusted, current = (monthly_results(scored, label) for label in ("adjusted", "current"))
    net = (adjusted["raw"] - adjusted["cost"]) - (current["raw"] - current["cost"])
    return mean_and_error(net, market.reindex(net.index))


def winner_rate_by_volatility(scored: pd.DataFrame) -> pd.DataFrame:
    """Share of stocks labelled winners in each volatility fifth (1 = calmest)."""
    fifth = np.ceil(scored.groupby("date")["volatility"].rank(pct=True) * 5).astype(int)
    return scored.groupby(fifth.rename("fifth"))[["label_current", "label_adjusted"]].mean()
