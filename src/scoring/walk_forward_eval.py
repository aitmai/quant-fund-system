"""
Walk-forward (out-of-sample) evaluation of the Stage 3 ranking model —
DESIGN.md §3 Stage 3, §13 Phase 3.

Trained only on earlier months, how well does the production pipeline rank
tickers in a month it has not seen, and is that skill or just volatility?

Folds: one per test month, trained on every earlier month except the
EMBARGO_MONTHS right before it, whose 21-trading-day labels are only
complete during the test month. Each fold builds a fresh pipeline through
build_ranking_pipeline(), the function the training script also uses.

Volatility baseline: outperform_label marks the top 10% by RAW return.
Volatile stocks land in the top 10% more often, and in the bottom 10% too,
so a model can score well above 0.50 AUC by picking them without knowing
which will rise. Each month is therefore also scored by a ranking with no
model behind it, most volatile first (lowest lowvol_z). Only what the model
adds over that line is evidence of skill. The report also shows how often
the picks land in the month's worst 10% and their extra return over the
average stock that month.

Known gaps:
  - monthly_features.py averages factors and forward returns over the same
    score dates, so a mid-month jump can reach both lowvol_z and the label.
    The embargo cannot catch overlap inside a row; the fix belongs there.
  - The embargo is in whole months: the last training label can still end a
    few days into the test month.
  - One month is noisy (AUC standard error about 0.04 with 50 positives in
    500 tickers). Read the mean of the months, not one month.
  - DESIGN.md §8.7 reserves the latest months as a one-time holdout, and
    this looks at them on every retrain. Monitor with it, never tune on it.
  - No portfolio, turnover or trading costs; that is Phase 10. Survivorship
    bias in the input dataset is not corrected either.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring.monthly_features import FEATURE_COLUMNS

# At least one full year of training months, so no fold is trained on only
# part of a calendar year. With the full 36-month dataset max_folds binds
# first and every fold trains on roughly two years or more.
MIN_TRAIN_MONTHS = 12

# Months left out between training and test. One month covers the
# 21-trading-day label horizon; raise it if LABEL_HORIZON_TRADING_DAYS grows.
EMBARGO_MONTHS = 1

# Matches the label definition: outperform_label marks the top decile.
TOP_DECILE_FRACTION = 0.10

# Forward return per (ticker, month), averaged like the label. Never a feature.
RETURN_COLUMN = "forward_return_pct"

PREDICTION_COLUMNS = ["month", "ticker", "outperform_label", "probability"]


@dataclass(frozen=True)
class RankingMetrics:
    """How one ranking of a month's tickers did. The picks are its top 10%."""

    auc: float | None  # None when the month has only one label class
    top_decile_precision: float  # share of the picks that are positives
    bottom_decile_share: float | None  # share of the picks in the month's worst 10%
    excess_return_pct: float | None  # picks' mean return minus the month's mean


@dataclass(frozen=True)
class FoldResult:
    """Out-of-sample metrics for one test month."""

    test_month: pd.Timestamp
    train_month_count: int
    train_row_count: int
    test_row_count: int
    positive_count: int
    auc: float | None  # None when the test month has only one label class
    top_decile_precision: float
    brier: float
    bottom_decile_share: float | None = None  # None without forward returns
    excess_return_pct: float | None = None
    volatility: RankingMetrics | None = None  # the no-model baseline


@dataclass(frozen=True)
class WalkForwardResult:
    """All folds plus metrics pooled over their concatenated predictions.
    Pooled fields are None when no fold was scored."""

    folds: list[FoldResult]  # ascending by test_month
    predictions: pd.DataFrame  # PREDICTION_COLUMNS, concatenated in fold order
    skipped: list[tuple[pd.Timestamp, str]]  # (test_month, reason)
    pooled_auc: float | None
    pooled_top_decile_precision: float | None
    pooled_brier: float | None
    base_rate: float | None

    def monthly(self, metric: str, ranking: str = "model") -> list[float]:
        """One metric per fold, for the "model" or the "volatility" ranking.
        Folds where it is undefined are left out, not counted as 0."""
        scored = self.folds if ranking == "model" else [f.volatility for f in self.folds if f.volatility]
        return [value for value in (getattr(s, metric) for s in scored) if value is not None]

    def mean(self, metric: str, ranking: str = "model") -> float | None:
        values = self.monthly(metric, ranking)
        return float(np.mean(values)) if values else None

    @property
    def mean_auc(self) -> float | None:
        return self.mean("auc")


def build_ranking_pipeline() -> Pipeline:
    """The production Stage 3 pipeline, unfitted. Used by both the training
    script and the evaluation below."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def _auc(y_true: np.ndarray, probability: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, probability))


def _brier(y_true: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((probability - y_true) ** 2))


def _top_decile(score: np.ndarray) -> np.ndarray:
    """Positions of the top 10% of rows by score (at least one row). Ties
    keep dataset order."""
    k = max(1, math.ceil(TOP_DECILE_FRACTION * len(score)))
    return np.argsort(-score, kind="stable")[:k]


def _top_decile_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    return float(y_true[_top_decile(score)].mean())


def _ranking_metrics(y_true: np.ndarray, score: np.ndarray, returns: pd.Series | None) -> RankingMetrics:
    bottom_share = excess = None
    if returns is not None:
        picks = _top_decile(score)
        in_bottom = (returns.rank(pct=True) <= TOP_DECILE_FRACTION).to_numpy()
        bottom_share = float(in_bottom[picks].mean())
        excess = float(returns.iloc[picks].mean() - returns.mean())
    return RankingMetrics(_auc(y_true, score), _top_decile_precision(y_true, score), bottom_share, excess)


def walk_forward_evaluate(
    dataset: pd.DataFrame,
    *,
    min_train_months: int = MIN_TRAIN_MONTHS,
    embargo_months: int = EMBARGO_MONTHS,
    max_folds: int | None = 12,
    pipeline_factory: Callable[[], Pipeline] = build_ranking_pipeline,
) -> WalkForwardResult:
    """Score each test month with a pipeline fit only on earlier months.

    dataset is build_monthly_dataset()'s output: ticker, month, the feature
    columns, outperform_label and, for the return metrics, optionally
    forward_return_pct. It is not modified. max_folds=None evaluates every
    eligible month. Months whose training window has a
    single label class are listed in `skipped`, not scored.
    """
    row_months = pd.to_datetime(dataset["month"])
    months = pd.DatetimeIndex(row_months.unique()).sort_values()

    test_positions = list(range(min_train_months + embargo_months, len(months)))
    if max_folds is not None:
        test_positions = test_positions[max(0, len(test_positions) - max_folds):]

    folds = []
    skipped = []
    prediction_frames = []
    for position in test_positions:
        test_month = months[position]
        train_month_count = position - embargo_months
        train = dataset[row_months < months[train_month_count]]
        test = dataset[row_months == test_month]

        if train["outperform_label"].nunique() < 2:
            skipped.append((test_month, "training window has one label class"))
            continue

        pipeline = pipeline_factory()
        pipeline.fit(train[FEATURE_COLUMNS], train["outperform_label"])
        probability = pipeline.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        y_true = test["outperform_label"].to_numpy(dtype=int)
        returns = test[RETURN_COLUMN].astype(float) if RETURN_COLUMN in test else None
        model = _ranking_metrics(y_true, probability, returns)
        # Most volatile first. A ticker with no reading ranks last: it stays
        # in the comparison without a made-up value.
        most_volatile = (-test["lowvol_z"].astype(float)).rank(na_option="top").to_numpy()

        folds.append(FoldResult(
            test_month=test_month,
            train_month_count=train_month_count,
            train_row_count=len(train),
            test_row_count=len(test),
            positive_count=int(y_true.sum()),
            auc=model.auc,
            top_decile_precision=model.top_decile_precision,
            brier=_brier(y_true, probability),
            bottom_decile_share=model.bottom_decile_share,
            excess_return_pct=model.excess_return_pct,
            volatility=_ranking_metrics(y_true, most_volatile, returns),
        ))
        prediction_frames.append(pd.DataFrame({
            "month": test_month,
            "ticker": test["ticker"].to_numpy(),
            "outperform_label": y_true,
            "probability": probability,
        }))

    if not folds:
        return WalkForwardResult(
            folds=[],
            predictions=pd.DataFrame(columns=PREDICTION_COLUMNS),
            skipped=skipped,
            pooled_auc=None,
            pooled_top_decile_precision=None,
            pooled_brier=None,
            base_rate=None,
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    all_true = predictions["outperform_label"].to_numpy()
    all_probability = predictions["probability"].to_numpy()
    return WalkForwardResult(
        folds=folds,
        predictions=predictions,
        skipped=skipped,
        pooled_auc=_auc(all_true, all_probability),
        pooled_top_decile_precision=_top_decile_precision(all_true, all_probability),
        pooled_brier=_brier(all_true, all_probability),
        base_rate=float(all_true.mean()),
    )


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_means(result: WalkForwardResult, ranking: str) -> str:
    extra = result.monthly("excess_return_pct", ranking)
    extra_text = f"{np.mean(extra):+.2f}%" if extra else "n/a"
    if len(extra) > 1:
        extra_text += f" (se {np.std(extra, ddof=1) / math.sqrt(len(extra)):.2f})"
    return (
        f"auc={_format_metric(result.mean('auc', ranking))}  "
        f"top-decile precision={_format_metric(result.mean('top_decile_precision', ranking))}  "
        f"worst-decile share={_format_metric(result.mean('bottom_decile_share', ranking))}  "
        f"extra return={extra_text}"
    )


def format_walk_forward_summary(result: WalkForwardResult) -> str:
    """Plain-text report: one row per fold, skipped months, the mean of the
    months for the model and for the volatility baseline, then pooled."""
    lines = [f"Walk-forward out-of-sample evaluation ({len(result.folds)} folds)"]
    for fold in result.folds:
        lines.append(
            f"  {fold.test_month:%Y-%m}  "
            f"auc={_format_metric(fold.auc)}  "
            f"top-decile precision={_format_metric(fold.top_decile_precision)}  "
            f"brier={_format_metric(fold.brier)}  "
            f"train months={fold.train_month_count}  "
            f"positives={fold.positive_count}/{fold.test_row_count}"
        )
    for month, reason in result.skipped:
        lines.append(f"  {month:%Y-%m}  skipped: {reason}")

    if result.folds:
        lines.append(f"  mean     {_format_means(result, 'model')}  brier={_format_metric(result.mean('brier'))}")
        if any(fold.volatility for fold in result.folds):
            lines.append(f"  no model {_format_means(result, 'volatility')}  (most volatile first)")
        constant_brier = result.base_rate * (1 - result.base_rate)
        lines.append(
            f"  pooled   auc={_format_metric(result.pooled_auc)}  "
            f"top-decile precision={_format_metric(result.pooled_top_decile_precision)}  "
            f"base rate={_format_metric(result.base_rate)}  "
            f"brier={_format_metric(result.pooled_brier)} "
            f"(always predicting the base rate: {_format_metric(constant_brier)})"
        )
        lines.append(
            "  note: these months are a holdout (DESIGN.md 8.7) — do not tune "
            "features or parameters against them"
        )
    elif result.skipped:
        lines.append("  pooled   n/a (every eligible month was skipped)")
    else:
        lines.append("  pooled   n/a (no eligible folds)")
    return "\n".join(lines)
