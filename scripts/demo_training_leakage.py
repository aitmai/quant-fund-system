"""
Show what look-ahead leakage does to the Stage 3 training set.

Prices here are pure random walks with identical volatility, so no factor
says anything about future returns: a model's coefficients should average
zero and its AUC on unseen data 0.50. A coefficient that is reliably away
from zero comes from the way the rows were built. The low-volatility factor
is the exposed one, because under the old rule its 60-day window could
include days that the label was measuring.

The factors are computed by the real Stage 2 code and the point-in-time
rows are built by the real label_monthly_features(). Only the old labelling
rule is re-created here, for comparison. No database is needed.

Usage:
    python scripts/demo_training_leakage.py             # several minutes
    python scripts/demo_training_leakage.py --seeds 10  # faster, noisier
"""

import argparse
import sys
from datetime import date, timedelta

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring.momentum_lowvol import compute_momentum_and_lowvol
from src.scoring.monthly_features import MONTHLY_TOP_DECILE_THRESHOLD, label_monthly_features

N_TICKERS = 200
N_DAYS = 1100
HISTORY_DAYS = 280  # enough for 12-1 month momentum
HORIZON = 21
FEATURES = ["momentum_z", "lowvol_z"]


def _zscore(values: dict) -> pd.Series:
    series = pd.Series(values)
    return (series - series.mean()) / series.std()


def simulate(seed: int):
    """Weekly (features, labels) frames from one random-walk market."""
    rng = np.random.default_rng(seed)
    dates = [d.date() for d in pd.bdate_range(date(2020, 1, 1), periods=N_DAYS)]
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (N_DAYS, N_TICKERS)), axis=0))
    tickers = [f"T{i:03d}" for i in range(N_TICKERS)]

    features, labels = [], []
    for i in range(HISTORY_DAYS, N_DAYS - HORIZON):
        day = dates[i]
        if day.weekday() != 0:
            continue
        window = prices[i - HISTORY_DAYS + 1 : i + 1]
        panel = pd.DataFrame({
            "ticker": np.repeat(tickers, HISTORY_DAYS),
            "date": np.tile(dates[i - HISTORY_DAYS + 1 : i + 1], N_TICKERS),
            "price": window.T.ravel(),
        })
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(panel)
        month = day - timedelta(days=day.day - 1)
        features.append(pd.DataFrame({
            "ticker": tickers, "month": month, "score_date": day,
            "momentum_z": _zscore(momentum)[tickers].to_numpy(),
            "lowvol_z": _zscore(lowvol)[tickers].to_numpy(),
        }))
        labels.append(pd.DataFrame({
            "ticker": tickers, "score_date": day,
            "forward_return_pct": (prices[i + HORIZON] / prices[i] - 1) * 100,
        }))
    return pd.concat(features, ignore_index=True), pd.concat(labels, ignore_index=True)


def monthly_features(weekly: pd.DataFrame) -> pd.DataFrame:
    grouped = weekly.groupby(["ticker", "month"], as_index=False)
    return grouped.agg(
        feature_date=("score_date", "max"),
        momentum_z=("momentum_z", "mean"),
        lowvol_z=("lowvol_z", "mean"),
    )


def old_rows(weekly: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The previous rule: average every week's forward return in the month."""
    monthly = labels.assign(month=[d - timedelta(days=d.day - 1) for d in labels["score_date"]])
    monthly = monthly.groupby(["ticker", "month"], as_index=False)["forward_return_pct"].mean()
    rows = monthly_features(weekly).merge(monthly, on=["ticker", "month"])
    rank = rows.groupby("month")["forward_return_pct"].rank(pct=True)
    rows["outperform_label"] = (rank >= MONTHLY_TOP_DECILE_THRESHOLD).astype(int)
    return rows


def point_in_time_rows(weekly: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    return label_monthly_features(monthly_features(weekly), labels)


def fit_and_score(build, train_market, test_market) -> tuple:
    """(lowvol_z coefficient, AUC on the unseen market)."""
    train, test = build(*train_market), build(*test_market)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[FEATURES], train["outperform_label"])
    coefficient = model[-1].coef_[0][FEATURES.index("lowvol_z")]
    auc = roc_auc_score(test["outperform_label"], model.predict_proba(test[FEATURES])[:, 1])
    return coefficient, auc


def _mean_and_ci(values) -> str:
    half_width = 1.96 * np.std(values, ddof=1) / np.sqrt(len(values))
    return f"{np.mean(values):+.4f} +/- {half_width:.4f}"


def main():
    parser = argparse.ArgumentParser(description="Demonstrate training-set leakage on random data.")
    parser.add_argument("--seeds", type=int, default=30, help="number of independent train/test market pairs (2 or more)")
    args = parser.parse_args()

    results = {"old": [], "point-in-time": []}
    for seed in range(args.seeds):
        train_market, test_market = simulate(2 * seed), simulate(2 * seed + 1)
        for name, build in (("old", old_rows), ("point-in-time", point_in_time_rows)):
            results[name].append(fit_and_score(build, train_market, test_market))

    print(f"Random-walk prices, {args.seeds} market pairs, mean +/- 95% interval")
    for name, rows in results.items():
        coefficients, aucs = zip(*rows)
        print(f"  {name:14s} lowvol_z coefficient {_mean_and_ci(coefficients)}   AUC {np.mean(aucs):.3f}")


if __name__ == "__main__":
    main()
