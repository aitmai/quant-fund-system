"""
Purged walk-forward validation for Stage 3 ML Ranking.

Stage 3 previously reported only in-sample accuracy, which on a ~10%
positive top-decile label cannot beat the ~90% all-negative baseline. This
module evaluates the production pipeline out-of-sample with expanding-window
folds and a 1-month embargo: a training row for feature month M carries
month M+1's label, whose forward window concludes during M+2, so month T-1
is not knowable training data for a month-T decision.

Metrics are ranking metrics because Stage 4/5 consume a ranking: AUC/AP,
precision@decile vs the ~10% base rate, monthly Spearman IC, Brier score,
and the naive all-negative accuracy baseline. Pure DataFrame functions with
no DB access, so the same code validates production and synthetic data.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring.monthly_features import FEATURE_COLUMNS

DEFAULT_EMBARGO_MONTHS = 1
DEFAULT_MIN_TRAIN_MONTHS = 12


def make_pipeline() -> Pipeline:
    """The single Stage 3 pipeline definition shared by training and validation."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def purged_walk_forward_splits(months, min_train_months=DEFAULT_MIN_TRAIN_MONTHS,
                               embargo_months=DEFAULT_EMBARGO_MONTHS):
    """Yield (train_months, test_month) expanding-window splits.

    Position-based over sorted distinct months, so a missing calendar month
    in the data widens the real time gap rather than shrinking the embargo.
    """
    ordered = sorted(set(months))
    for idx, test_month in enumerate(ordered):
        train_end = idx - embargo_months  # exclusive
        if train_end >= min_train_months:
            yield ordered[:train_end], test_month


def _precision_at_decile(month_df: pd.DataFrame) -> float:
    """Share of the top-decile predicted tickers that truly outperformed."""
    k = max(1, int(round(len(month_df) * 0.10)))
    return float(month_df.nlargest(k, "p_outperform")["outperform_label"].mean())


def _spearman(x: pd.Series, y: pd.Series) -> Optional[float]:
    if x.nunique() < 2 or y.nunique() < 2:
        return None
    return float(x.rank().corr(y.rank()))


def walk_forward_validate(dataset: pd.DataFrame,
                          feature_columns=FEATURE_COLUMNS,
                          min_train_months=DEFAULT_MIN_TRAIN_MONTHS,
                          embargo_months=DEFAULT_EMBARGO_MONTHS) -> Optional[dict]:
    """Out-of-sample evaluation of the Stage 3 pipeline on `dataset`.

    Returns None when there is not enough history for even one honest fold;
    the caller must surface that, never fall back to in-sample numbers.
    """
    if dataset.empty or "month" not in dataset:
        return None
    has_return = "forward_return_pct" in dataset.columns
    scored_cols = ["ticker", "month", "outperform_label"]
    if has_return:
        scored_cols.append("forward_return_pct")

    by_month = {month: group for month, group in dataset.groupby("month")}
    ordered = sorted(by_month)
    train = None
    predictions = []
    for idx, test_month in enumerate(ordered):
        add_idx = idx - embargo_months - 1
        if add_idx >= 0:
            part = by_month[ordered[add_idx]]
            train = part if train is None else pd.concat([train, part], ignore_index=True)
        if train is None or idx - embargo_months < min_train_months:
            continue
        if train["outperform_label"].nunique() < 2:
            continue
        pipeline = make_pipeline()
        pipeline.fit(train[feature_columns], train["outperform_label"])
        test = by_month[test_month]
        scored = test[scored_cols].copy()
        scored["p_outperform"] = pipeline.predict_proba(test[feature_columns])[:, 1]
        predictions.append(scored)

    if not predictions:
        return None
    oos = pd.concat(predictions, ignore_index=True)
    y = oos["outperform_label"]
    if y.nunique() < 2:
        return None

    monthly = list(oos.groupby("month"))
    precision = float(np.mean([_precision_at_decile(g) for _, g in monthly]))
    base_rate = float(y.mean())
    result = {
        "folds": len(predictions),
        "oos_rows": int(len(oos)),
        "oos_months": int(oos["month"].nunique()),
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y, oos["p_outperform"])),
        "average_precision": float(average_precision_score(y, oos["p_outperform"])),
        "precision_at_decile": precision,
        "lift_at_decile": precision / base_rate if base_rate else None,
        "brier_score": float(brier_score_loss(y, oos["p_outperform"])),
        "naive_accuracy": float(1.0 - base_rate),
    }
    if has_return:
        ics = [_spearman(g["p_outperform"], g["forward_return_pct"]) for _, g in monthly]
        ics = [ic for ic in ics if ic is not None]
        result["information_coefficient"] = float(np.mean(ics)) if ics else None
    return result


def format_validation(result: Optional[dict]) -> str:
    """One-line human summary for logs / ml_models.notes."""
    if result is None:
        return ("walk-forward validation: insufficient history for an "
                "honest out-of-sample fold — model quality UNKNOWN")
    ic = result.get("information_coefficient")
    ic_part = f"IC={ic:.3f} " if ic is not None else ""
    return (
        f"walk-forward OOS ({result['folds']} folds, {result['oos_rows']} rows): "
        f"AUC={result['roc_auc']:.3f} AP={result['average_precision']:.3f} "
        f"precision@decile={result['precision_at_decile']:.3f} "
        f"(base {result['base_rate']:.3f}, lift {result['lift_at_decile']:.2f}x) "
        f"{ic_part}Brier={result['brier_score']:.4f} "
        f"naive_accuracy={result['naive_accuracy']:.3f}"
    )
