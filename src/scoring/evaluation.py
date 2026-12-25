"""
Out-of-sample evaluation for the Stage 3 ranking model.

The training script used to report accuracy on the same rows the model
was fitted on. That number is close to useless for a ranking model: it
mostly tells you the model can remember its own training set, not
whether the factor signal holds up on months it has never seen.

This module evaluates the model the way it would actually be used.
For each test month, a fresh copy of the production pipeline is fitted
only on earlier months, then scored on that test month. The window
expands as time moves forward, so later folds train on more history,
the same way the monthly retrain does in production.

One detail matters here. Labels are 21-trading-day forward returns
(see compute_labels.py), so the label for a score date late in month M
is decided by prices well into month M+1. If month M were in the
training set while month M+1 was the test set, part of the test period
would already be inside the training labels. That is leakage, and it
makes the result look better than it is. The embargo below keeps one
full month between the last training month and the test month, so no
training label window can reach into the test month.

A plain random train/test split would have the same problem in a worse
form, since neighbouring months share overlapping label windows. That
is why the split here is by month, in time order, never shuffled.

What this measures, and what it does not: it measures ranking quality
out of sample (does the model put future top-decile stocks near the
top?). It is not a backtest. There are no trading costs, no slippage,
no position sizing and no survivorship correction here, so a good
score in this module does not mean the strategy makes money. That
belongs to the Phase 10 backtest engine in DESIGN.md.

One more honest caveat: features and labels are monthly averages of
weekly rows (see monthly_features.py), so this evaluates the model at
the grain it is actually trained on, not at a clean single
point-in-time prediction date.
"""

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# A year of monthly history before the first test month. With the
# 36-month training window this still leaves roughly 23 test folds,
# and a shorter minimum would judge the model on folds trained on very
# little data.
DEFAULT_MIN_TRAIN_MONTHS = 12

# One month of embargo covers the 21-trading-day label horizon: a
# label from the last training month finishes before the test month
# starts. See the module docstring.
DEFAULT_EMBARGO_MONTHS = 1

# Matches the label definition: outperform means top decile of forward
# returns, so precision in the predicted top decile is the metric that
# lines up with what the model is asked to find.
DEFAULT_TOP_FRACTION = 0.10


@dataclass(frozen=True)
class FoldResult:
    test_month: date
    train_months: int
    train_rows: int
    test_rows: int
    roc_auc: float
    precision_at_top: float
    base_rate: float
    lift: Optional[float]
    brier_score: float


@dataclass(frozen=True)
class SkippedFold:
    test_month: date
    reason: str


@dataclass(frozen=True)
class OOSPrediction:
    month: date
    ticker: Optional[str]
    score: float
    label: int


@dataclass(frozen=True)
class WalkForwardResult:
    folds: Tuple[FoldResult, ...]
    skipped_folds: Tuple[SkippedFold, ...]
    pooled_roc_auc: Optional[float]
    oos_rows: int
    predictions: Tuple[OOSPrediction, ...] = ()

    def summary(self) -> Dict[str, Optional[float]]:
        """One dict the training script can print or store. Metric
        values are None when no fold could be evaluated, rather than a
        made-up zero that would read as a real result."""
        if not self.folds:
            return {
                "folds": 0,
                "skipped_folds": len(self.skipped_folds),
                "oos_rows": 0,
                "mean_roc_auc": None,
                "pooled_roc_auc": None,
                "mean_precision_at_top": None,
                "mean_base_rate": None,
                "mean_lift": None,
                "mean_brier_score": None,
            }
        lifts = [f.lift for f in self.folds if f.lift is not None]
        return {
            "folds": len(self.folds),
            "skipped_folds": len(self.skipped_folds),
            "oos_rows": self.oos_rows,
            "mean_roc_auc": _mean([f.roc_auc for f in self.folds]),
            "pooled_roc_auc": self.pooled_roc_auc,
            "mean_precision_at_top": _mean([f.precision_at_top for f in self.folds]),
            "mean_base_rate": _mean([f.base_rate for f in self.folds]),
            "mean_lift": _mean(lifts) if lifts else None,
            "mean_brier_score": _mean([f.brier_score for f in self.folds]),
        }


def build_ranking_pipeline() -> Pipeline:
    """The Stage 3 model, in one place.

    Training and evaluation both build the model through here so the
    evaluation always measures the pipeline that actually ships, not a
    copy that can quietly drift away from it.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def walk_forward_evaluate(
    dataset: pd.DataFrame,
    feature_columns: Sequence[str],
    label_column: str = "outperform_label",
    month_column: str = "month",
    min_train_months: int = DEFAULT_MIN_TRAIN_MONTHS,
    embargo_months: int = DEFAULT_EMBARGO_MONTHS,
    top_fraction: float = DEFAULT_TOP_FRACTION,
    pipeline_factory: Callable[[], Pipeline] = build_ranking_pipeline,
) -> WalkForwardResult:
    """Expanding-window, purged evaluation over monthly rows.

    dataset has one row per (ticker, month) with the feature columns and
    a 0/1 label. Months without enough earlier history are simply not
    test months yet.
    Months that qualify but cannot be scored (for example a test month
    where every label is the same class) are reported in
    skipped_folds with the reason, never silently dropped or scored
    as zero.
    """
    _validate_arguments(dataset, feature_columns, label_column, month_column,
                        min_train_months, embargo_months, top_fraction)
    if dataset.empty:
        return WalkForwardResult(folds=(), skipped_folds=(), pooled_roc_auc=None, oos_rows=0)

    df = dataset.copy()
    df["_month_ordinal"] = _month_ordinals(df[month_column])
    df[label_column] = df[label_column].astype(int)
    sort_columns = ["_month_ordinal"] + (["ticker"] if "ticker" in df.columns else [])
    df = df.sort_values(sort_columns).reset_index(drop=True)

    folds: List[FoldResult] = []
    skipped: List[SkippedFold] = []
    pooled_labels: List[int] = []
    pooled_scores: List[float] = []
    predictions: List[OOSPrediction] = []

    for test_ordinal in sorted(df["_month_ordinal"].unique()):
        test_month = _month_start(test_ordinal)
        # Last training month allowed. With an embargo of 1 and a test
        # month of June, training may use up to April, May is the
        # embargo month, and no April label (21 trading days forward)
        # can reach into June.
        train_cutoff = test_ordinal - embargo_months - 1
        train = df[df["_month_ordinal"] <= train_cutoff]
        train_months = int(train["_month_ordinal"].nunique())
        if train_months < min_train_months:
            continue
        test = df[df["_month_ordinal"] == test_ordinal]

        if train[label_column].nunique() < 2:
            skipped.append(SkippedFold(test_month, "training window has only one label class"))
            continue
        pipeline = pipeline_factory()
        pipeline.fit(train[list(feature_columns)], train[label_column])
        scores = _positive_class_scores(pipeline, test[list(feature_columns)])
        labels = test[label_column].tolist()
        tie_breakers = test["ticker"].astype(str).tolist() if "ticker" in test.columns else None
        tickers = test["ticker"].astype(str).tolist() if "ticker" in test.columns else [None] * len(test)
        predictions.extend(
            OOSPrediction(test_month, ticker, score, int(label))
            for ticker, score, label in zip(tickers, scores, labels)
        )

        if test[label_column].nunique() < 2:
            skipped.append(SkippedFold(test_month, "test month has only one label class"))
            continue

        precision = _precision_at_top(labels, scores, top_fraction, tie_breakers)
        base_rate = _mean(labels)
        folds.append(FoldResult(
            test_month=test_month,
            train_months=train_months,
            train_rows=len(train),
            test_rows=len(test),
            roc_auc=float(roc_auc_score(labels, scores)),
            precision_at_top=precision,
            base_rate=base_rate,
            lift=(precision / base_rate) if base_rate > 0 else None,
            brier_score=_mean([(score - label) ** 2 for score, label in zip(scores, labels)]),
        ))
        pooled_labels.extend(labels)
        pooled_scores.extend(scores)

    pooled_auc = None
    if len(set(pooled_labels)) == 2:
        pooled_auc = float(roc_auc_score(pooled_labels, pooled_scores))
    return WalkForwardResult(
        folds=tuple(folds),
        skipped_folds=tuple(skipped),
        pooled_roc_auc=pooled_auc,
        oos_rows=len(pooled_labels),
        predictions=tuple(predictions),
    )


def _validate_arguments(dataset, feature_columns, label_column, month_column,
                        min_train_months, embargo_months, top_fraction):
    if not feature_columns:
        raise ValueError("feature_columns must not be empty")
    missing = [c for c in list(feature_columns) + [label_column, month_column]
               if c not in dataset.columns]
    if missing:
        raise ValueError(f"dataset is missing required columns: {missing}")
    if min_train_months < 1:
        raise ValueError("min_train_months must be at least 1")
    if embargo_months < 0:
        raise ValueError("embargo_months must not be negative")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    if dataset.empty:
        return
    labels = set(dataset[label_column].dropna().unique())
    if dataset[label_column].isna().any() or not labels.issubset({0, 1}):
        raise ValueError(f"{label_column} must contain only 0/1 labels, got {sorted(labels)}")
    if "ticker" in dataset.columns:
        ordinals = _month_ordinals(dataset[month_column])
        keys = pd.DataFrame({"ticker": dataset["ticker"], "month": ordinals})
        if keys.duplicated().any():
            raise ValueError("dataset must have one row per (ticker, month)")


def _month_ordinals(months: pd.Series) -> pd.Series:
    """Month as a single increasing integer (year * 12 + month), so
    embargo arithmetic is plain subtraction and December to January
    needs no special case."""
    try:
        parsed = pd.to_datetime(months)
    except (ValueError, TypeError) as exc:
        raise ValueError("month column must contain dates") from exc
    if parsed.isna().any():
        raise ValueError("month column must not contain missing dates")
    return (parsed.dt.year * 12 + parsed.dt.month).astype(int)


def _month_start(ordinal: int) -> date:
    year = (ordinal - 1) // 12
    return date(year, ordinal - year * 12, 1)


def _positive_class_scores(pipeline: Pipeline, features: pd.DataFrame) -> List[float]:
    probabilities = pipeline.predict_proba(features)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError("pipeline was not fitted on both label classes")
    column = classes.index(1)
    return [float(p) for p in probabilities[:, column]]


def _precision_at_top(labels, scores, top_fraction, tie_breakers=None) -> float:
    """Share of true outperformers inside the highest-scored slice.

    Ties are broken by ticker name so the result is deterministic and
    does not depend on the row order the database happened to return.
    """
    if not labels:
        raise ValueError("cannot score an empty test month")
    frame = pd.DataFrame({
        "label": list(labels),
        "score": list(scores),
        "tie_breaker": list(tie_breakers) if tie_breakers is not None
                       else [str(i) for i in range(len(labels))],
    })
    top_n = max(1, math.ceil(top_fraction * len(frame)))
    top = frame.sort_values(
        ["score", "tie_breaker"], ascending=[False, True]
    ).head(top_n)
    return float(top["label"].mean())


def _mean(values) -> float:
    values = list(values)
    return float(sum(values) / len(values))
