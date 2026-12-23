"""
Guard tests for the walk-forward (out-of-sample) evaluation of the Stage 3
ranking model:

  - neither a test month nor the embargoed month before it is ever in that
    fold's training rows, and preprocessing is fitted on training rows only;
  - degenerate months are handled explicitly, not dropped silently;
  - metrics are exact on hand-computable numbers;
  - the no-model volatility ranking is scored on the same rows as the model,
    and in a market where no stock is better than another it matches it;
  - the training script ships the pipeline that was evaluated.
"""

import contextlib
import importlib.util
import io
import sys
import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.scoring import monthly_features
from src.scoring.walk_forward_eval import (
    EMBARGO_MONTHS,
    MIN_TRAIN_MONTHS,
    PREDICTION_COLUMNS,
    FoldResult,
    RankingMetrics,
    WalkForwardResult,
    build_ranking_pipeline,
    format_walk_forward_summary,
    walk_forward_evaluate,
)

spec = importlib.util.spec_from_file_location("train_ml_ranking_model", "scripts/train_ml_ranking_model.py")
train_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_script)

FEATURES = ["momentum_z", "quality_z", "value_z", "lowvol_z"]


def month_list(n, start="2024-01-01"):
    return [pd.Timestamp(start) + pd.DateOffset(months=i) for i in range(n)]


def make_dataset(n_months=18, per_month=20, seed=0, label_fn=None):
    """Synthetic monthly (ticker, month) dataset with all four features.

    Default labels: the first 3 tickers of every month are positives, the
    rest negatives — both classes in every month, same in every fold.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for mi, month in enumerate(month_list(n_months)):
        x = rng.normal(size=(per_month, len(FEATURES)))
        if label_fn is None:
            labels = np.array([1] * 3 + [0] * (per_month - 3))
        else:
            labels = np.asarray(label_fn(mi, x))
        for k in range(per_month):
            row = {"ticker": f"T{k:03d}", "month": month}
            row.update({f: float(x[k, j]) for j, f in enumerate(FEATURES)})
            row["outperform_label"] = int(labels[k])
            rows.append(row)
    return pd.DataFrame(rows)


class _SpyPipe:
    """Minimal stand-in for a sklearn Pipeline that records the rows it sees.

    Probabilities default to a squashed first feature, so folds are
    deterministic; `probs` pins them outright.
    """

    def __init__(self, rec, probs=None):
        self.rec = rec
        self.probs = None if probs is None else np.asarray(probs, dtype=float)
        rec["instances"].append(self)

    def fit(self, X, y):
        self.rec["fits"].append({"index": list(X.index), "y": list(y), "X": X.copy()})
        return self

    def predict_proba(self, X):
        self.rec["scores"].append(list(X.index))
        if self.probs is not None:
            p = self.probs[: len(X)]
        else:
            z = X.iloc[:, 0].to_numpy(dtype=float)
            p = 1.0 / (1.0 + np.exp(-z))
        p = np.asarray(p, dtype=float)
        return np.column_stack([1.0 - p, p])


def spy_factory(rec, probs=None):
    def factory():
        return _SpyPipe(rec, probs=probs)

    return factory


def empty_recorder():
    return {"fits": [], "scores": [], "instances": []}


class WalkForwardLeakageGuards(unittest.TestCase):
    def setUp(self):
        self.ds = make_dataset(18, 20, seed=1)
        self.months = month_list(18)
        self.rec = empty_recorder()
        self.result = walk_forward_evaluate(
            self.ds,
            min_train_months=12,
            max_folds=None,
            pipeline_factory=spy_factory(self.rec),
        )

    # --- shape, ordering, expanding window -------------------------------

    def test_defaults(self):
        self.assertEqual(MIN_TRAIN_MONTHS, 12)
        self.assertEqual(EMBARGO_MONTHS, 1)
        rec = empty_recorder()
        res = walk_forward_evaluate(self.ds, pipeline_factory=spy_factory(rec))
        # 12 training months + 1 embargoed month come before the first test month
        self.assertEqual([f.test_month for f in res.folds], self.months[13:])
        # 26 months leave 13 eligible test months; the default keeps the last 12
        res = walk_forward_evaluate(make_dataset(26, 20), pipeline_factory=spy_factory(empty_recorder()))
        self.assertEqual([f.test_month for f in res.folds], month_list(26)[-12:])

    def test_result_types(self):
        self.assertIsInstance(self.result, WalkForwardResult)
        self.assertTrue(self.result.folds)
        for fold in self.result.folds:
            self.assertIsInstance(fold, FoldResult)

    def test_folds_are_chronological_and_expanding(self):
        test_months = [f.test_month for f in self.result.folds]
        self.assertEqual(test_months, self.months[13:])
        for i, fold in enumerate(self.result.folds):
            self.assertEqual(fold.train_month_count, 12 + i)
            self.assertEqual(fold.train_row_count, (12 + i) * 20)
            self.assertEqual(fold.test_row_count, 20)
            self.assertEqual(fold.positive_count, 3)

    def test_max_folds_keeps_the_most_recent_months(self):
        rec = empty_recorder()
        res = walk_forward_evaluate(
            self.ds, min_train_months=6, max_folds=3, pipeline_factory=spy_factory(rec)
        )
        self.assertEqual([f.test_month for f in res.folds], self.months[-3:])

    # --- the leakage guards ----------------------------------------------

    def test_no_fold_trains_on_or_after_its_test_month(self):
        self.assertEqual(len(self.rec["fits"]), len(self.result.folds))
        for fold, fit in zip(self.result.folds, self.rec["fits"]):
            train_months = self.ds.loc[fit["index"], "month"]
            self.assertLess(
                train_months.max(),
                fold.test_month,
                msg=f"fold {fold.test_month}: training rows reach into its own test month",
            )

    def test_every_fold_scores_only_its_own_test_month(self):
        self.assertEqual(len(self.rec["scores"]), len(self.result.folds))
        for fold, scored in zip(self.result.folds, self.rec["scores"]):
            scored_months = self.ds.loc[scored, "month"]
            self.assertTrue((scored_months == fold.test_month).all())
            self.assertEqual(len(scored), fold.test_row_count)

    def test_training_set_is_every_row_before_the_embargoed_month(self):
        for fold, fit in zip(self.result.folds, self.rec["fits"]):
            embargoed_month = fold.test_month - pd.DateOffset(months=1)
            expected = self.ds.index[self.ds["month"] < embargoed_month].tolist()
            self.assertEqual(sorted(fit["index"]), sorted(expected))

    def test_embargo_zero_trains_right_up_to_the_test_month(self):
        rec = empty_recorder()
        res = walk_forward_evaluate(
            self.ds, min_train_months=12, embargo_months=0, max_folds=None, pipeline_factory=spy_factory(rec)
        )
        self.assertEqual([f.test_month for f in res.folds], self.months[12:])
        for fold, fit in zip(res.folds, rec["fits"]):
            expected = self.ds.index[self.ds["month"] < fold.test_month].tolist()
            self.assertEqual(sorted(fit["index"]), sorted(expected))

    def test_every_fold_gets_a_fresh_pipeline(self):
        n = len(self.result.folds)
        self.assertEqual(len(self.rec["instances"]), n)
        self.assertEqual(len({id(p) for p in self.rec["instances"]}), n)

    def test_imputation_is_fitted_on_training_months_only(self):
        train_month, embargoed_month, test_month = month_list(3)
        rows = []
        for k, v in enumerate([1.0, 2.0, None]):
            rows.append(
                {
                    "ticker": f"T{k}",
                    "month": train_month,
                    "momentum_z": v,
                    "quality_z": 0.0,
                    "value_z": 0.0,
                    "lowvol_z": 0.0,
                    "outperform_label": 1 if k == 0 else 0,
                }
            )
        for month in (embargoed_month, test_month):
            for k in range(4):
                rows.append(
                    {
                        "ticker": f"T{k}",
                        "month": month,
                        "momentum_z": 1_000_000.0,
                        "quality_z": 0.0,
                        "value_z": 0.0,
                        "lowvol_z": 0.0,
                        "outperform_label": 1 if k == 0 else 0,
                    }
                )
        ds = pd.DataFrame(rows)
        made = []

        def factory():
            pipe = build_ranking_pipeline()
            made.append(pipe)
            return pipe

        res = walk_forward_evaluate(
            ds, min_train_months=1, max_folds=None, pipeline_factory=factory
        )
        self.assertEqual([f.test_month for f in res.folds], [test_month])
        self.assertEqual(len(made), 1)
        # train momentum is [1, 2, missing] -> median 1.5. If the embargoed or
        # test month (all 1_000_000) had leaked into the imputer the median
        # would be huge.
        statistics = made[0].named_steps["imputer"].statistics_
        self.assertAlmostEqual(float(statistics[0]), 1.5, places=6)

    # --- degenerate inputs ------------------------------------------------

    def test_too_little_history_returns_an_empty_result(self):
        small = make_dataset(5, 10)
        res = walk_forward_evaluate(
            small, min_train_months=12, max_folds=None, pipeline_factory=spy_factory(empty_recorder())
        )
        self.assertEqual(res.folds, [])
        self.assertEqual(res.skipped, [])
        self.assertIsNone(res.pooled_auc)
        self.assertIsNone(res.pooled_top_decile_precision)
        self.assertIsNone(res.pooled_brier)
        self.assertIsNone(res.base_rate)
        self.assertEqual(len(res.predictions), 0)
        for col in ("month", "ticker", "outperform_label", "probability"):
            self.assertIn(col, res.predictions.columns)

    def test_single_class_test_month_has_no_auc_but_is_still_scored(self):
        months = month_list(14)

        def labels(mi, x):
            if mi == 13:
                return np.zeros(10)
            return np.array([1] * 3 + [0] * 7)

        ds = make_dataset(14, 10, label_fn=labels)
        rec = empty_recorder()
        res = walk_forward_evaluate(
            ds, min_train_months=11, max_folds=None, pipeline_factory=spy_factory(rec)
        )
        self.assertEqual([f.test_month for f in res.folds], months[12:])
        last = res.folds[-1]
        self.assertIsNone(last.auc)
        self.assertEqual(last.positive_count, 0)
        self.assertIsNotNone(last.brier)
        self.assertIsNotNone(last.top_decile_precision)
        scored_last = res.predictions[res.predictions["month"] == months[13]]
        self.assertEqual(len(scored_last), 10)
        # the other fold still has both classes, so pooled AUC stays defined
        self.assertIsNotNone(res.pooled_auc)

    def test_single_class_training_window_is_skipped_with_a_reason(self):
        months = month_list(14)

        # month 11 has positives but is embargoed for month 12, so month 12 has
        # no positives to train on and month 13 does
        def labels(mi, x):
            if mi < 11:
                return np.zeros(10)
            return np.array([1] * 3 + [0] * 7)

        ds = make_dataset(14, 10, label_fn=labels)
        rec = empty_recorder()
        res = walk_forward_evaluate(
            ds, min_train_months=11, max_folds=None, pipeline_factory=spy_factory(rec)
        )
        self.assertEqual(len(res.skipped), 1)
        skipped_month, reason = res.skipped[0]
        self.assertEqual(skipped_month, months[12])
        self.assertIsInstance(reason, str)
        self.assertTrue(reason)
        self.assertEqual([f.test_month for f in res.folds], [months[13]])

    # --- metric definitions on pinned probabilities -----------------------

    def test_fold_and_pooled_metrics_for_known_probabilities(self):
        ds = make_dataset(13, 20, seed=2)  # test month = month 12
        probs = np.array(
            [
                0.90, 0.10, 0.20, 0.85, 0.70, 0.60, 0.55, 0.50, 0.45, 0.40,
                0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.08, 0.05, 0.03, 0.01,
            ]
        )
        y = np.array([1, 1, 1] + [0] * 17)

        res = walk_forward_evaluate(
            ds, min_train_months=11, max_folds=None, pipeline_factory=spy_factory(empty_recorder(), probs=probs)
        )
        self.assertEqual(len(res.folds), 1)
        fold = res.folds[0]
        self.assertEqual(fold.test_month, month_list(13)[12])
        self.assertEqual(fold.test_row_count, 20)
        self.assertEqual(fold.positive_count, 3)

        # top 10% of 20 rows = 2 rows: 0.90 (positive) and 0.85 (negative) -> 0.5
        self.assertAlmostEqual(fold.top_decile_precision, 0.5, places=9)
        expected_brier = float(np.mean((probs - y) ** 2))
        self.assertAlmostEqual(fold.brier, expected_brier, places=9)
        self.assertAlmostEqual(fold.auc, float(roc_auc_score(y, probs)), places=9)

        self.assertAlmostEqual(res.pooled_auc, float(roc_auc_score(y, probs)), places=9)
        self.assertAlmostEqual(res.pooled_brier, expected_brier, places=9)
        self.assertAlmostEqual(res.pooled_top_decile_precision, 0.5, places=9)
        self.assertAlmostEqual(res.base_rate, 3 / 20, places=9)

        preds = res.predictions.reset_index(drop=True)
        self.assertEqual(len(preds), 20)
        self.assertTrue(np.allclose(preds["probability"].to_numpy(dtype=float), probs))
        self.assertTrue((preds["outperform_label"].to_numpy(dtype=int) == y).all())
        self.assertTrue((preds["month"] == month_list(13)[12]).all())
        self.assertEqual(sorted(preds["ticker"].tolist()), sorted(f"T{k:03d}" for k in range(20)))

    # --- plumbing ---------------------------------------------------------

    def test_build_ranking_pipeline_matches_the_production_model(self):
        pipe = build_ranking_pipeline()
        self.assertEqual([name for name, _ in pipe.steps], ["imputer", "scaler", "classifier"])
        clf = pipe.named_steps["classifier"]
        self.assertEqual(type(clf).__name__, "LogisticRegression")
        self.assertEqual(clf.max_iter, 1000)
        self.assertEqual(pipe.named_steps["imputer"].strategy, "median")
        self.assertEqual(type(pipe.named_steps["scaler"]).__name__, "StandardScaler")

    def test_summary_mentions_folds_pooled_and_base_rate(self):
        text = format_walk_forward_summary(self.result)
        self.assertIn("pooled", text.lower())
        self.assertIn(self.result.folds[0].test_month.strftime("%Y-%m"), text)
        self.assertIn("base rate", text.lower())

    def test_summary_reports_mean_of_months_and_the_brier_reference(self):
        months = month_list(3)
        folds = [
            FoldResult(month, 12, 240, 20, 2, auc=auc, top_decile_precision=precision, brier=0.08)
            for month, auc, precision in zip(months, [0.6, None, 0.7], [0.5, 0.0, 0.1])
        ]
        result = WalkForwardResult(
            folds=folds,
            predictions=pd.DataFrame(columns=PREDICTION_COLUMNS),
            skipped=[],
            pooled_auc=0.61,
            pooled_top_decile_precision=0.3,
            pooled_brier=0.08,
            base_rate=0.1,
        )
        lines = format_walk_forward_summary(result).splitlines()
        mean_line, pooled_line, holdout_line = lines[-3:]
        # the month without an AUC is left out of the mean AUC, not counted as 0
        self.assertIn("auc=0.6500", mean_line)
        self.assertIn("top-decile precision=0.2000", mean_line)
        # a constant forecast of the base rate scores 0.1 * 0.9
        self.assertIn("0.0900", pooled_line)
        self.assertIn("holdout", holdout_line.lower())

    def test_evaluation_detects_a_planted_signal(self):
        # Real pipeline, not the spy: in every month the label follows the
        # first feature (with noise), so a working evaluation must report an
        # AUC clearly above chance rather than a constant.
        def label(mi, x):
            return (x[:, 0] + 0.2 * x[:, 1] > 0.6).astype(int)

        ds = make_dataset(16, 40, seed=7, label_fn=label)
        res = walk_forward_evaluate(ds, max_folds=None)
        self.assertTrue(res.folds)
        self.assertIsNotNone(res.pooled_auc)
        self.assertIsNotNone(res.mean_auc)
        self.assertGreater(float(res.pooled_auc or 0.0), 0.7)
        self.assertGreater(float(res.mean_auc or 0.0), 0.7)
        for fold in res.folds:
            self.assertGreater(float(fold.auc or 0.0), 0.6)

    def test_summary_handles_an_empty_result(self):
        res = walk_forward_evaluate(
            make_dataset(3, 10), min_train_months=12, max_folds=None, pipeline_factory=spy_factory(empty_recorder())
        )
        text = format_walk_forward_summary(res)
        self.assertIsInstance(text, str)
        self.assertTrue(text.strip())


class VolatilityBaseline(unittest.TestCase):
    """The label is the top 10% by raw return, so volatile stocks win it more
    often without being better. Every fold is therefore also scored by a
    ranking that uses no model: most volatile stock first."""

    def evaluate_one_month(self, lowvol, returns, probs):
        n = len(returns)
        ds = make_dataset(3, n)
        test_rows = ds["month"] == month_list(3)[2]
        ds["forward_return_pct"] = 0.0
        ds.loc[test_rows, "forward_return_pct"] = returns
        ds.loc[test_rows, "lowvol_z"] = lowvol
        rec = empty_recorder()
        res = walk_forward_evaluate(ds, min_train_months=1, pipeline_factory=spy_factory(rec, probs=probs))
        self.assertEqual(len(res.folds), 1)
        return res, rec

    def test_both_rankings_are_scored_on_hand_computed_numbers(self):
        # 20 stocks: labels are the first 3 rows, picks are 2 rows (10%)
        returns = [30.0, 20.0, 10.0] + [3.0] * 15 + [-25.0, -50.0]  # mean 1.5
        probs = np.linspace(0.9, 0.1, 20)  # the model picks rows 0 and 1
        lowvol = np.linspace(-0.5, 0.5, 20)
        lowvol[[0, 19]] = [-3.0, -2.0]  # the most volatile are rows 0 and 19
        res, _ = self.evaluate_one_month(lowvol, returns, probs)
        fold = res.folds[0]

        self.assertAlmostEqual(fold.top_decile_precision, 1.0)
        self.assertAlmostEqual(fold.bottom_decile_share, 0.0)
        self.assertAlmostEqual(fold.excess_return_pct, 23.5)

        y = np.array([1] * 3 + [0] * 17)
        self.assertAlmostEqual(fold.volatility.auc, roc_auc_score(y, -lowvol))
        self.assertAlmostEqual(fold.volatility.top_decile_precision, 0.5)
        self.assertAlmostEqual(fold.volatility.bottom_decile_share, 0.5)
        self.assertAlmostEqual(fold.volatility.excess_return_pct, -11.5)

    def test_a_stock_without_a_volatility_reading_ranks_last_and_is_kept(self):
        lowvol = np.linspace(-1.0, 1.0, 20)
        lowvol[0] = np.nan  # a winner nobody can rank by volatility
        res, _ = self.evaluate_one_month(lowvol, [0.0] * 20, None)
        y = np.array([1] * 3 + [0] * 17)
        worst_score = np.where(np.isnan(lowvol), -99.0, -lowvol)
        self.assertAlmostEqual(res.folds[0].volatility.auc, roc_auc_score(y, worst_score))

    def test_the_model_never_sees_the_forward_return(self):
        _, rec = self.evaluate_one_month([0.0] * 20, [0.0] * 20, None)
        self.assertEqual(list(rec["fits"][0]["X"].columns), FEATURES)

    def test_without_returns_only_the_return_metrics_are_missing(self):
        res = walk_forward_evaluate(make_dataset(16, 20), pipeline_factory=spy_factory(empty_recorder()))
        self.assertIsNone(res.folds[0].excess_return_pct)
        self.assertIsNone(res.folds[0].volatility.bottom_decile_share)
        self.assertIsNotNone(res.folds[0].volatility.auc)
        self.assertIsNone(res.mean("excess_return_pct"))
        self.assertIn("extra return=n/a", format_walk_forward_summary(res))

    def test_in_a_market_without_skill_the_model_only_finds_volatility(self):
        # Every stock has the same expected return; only volatility differs.
        rng = np.random.default_rng(11)
        volatility = np.exp(rng.normal(0.0, 0.35, 400))
        frames = []
        for month in month_list(25):
            frame = pd.DataFrame(rng.normal(size=(400, 4)), columns=FEATURES)
            frame["lowvol_z"] = -(volatility - volatility.mean()) / volatility.std()
            frame["forward_return_pct"] = 8.0 * volatility * rng.normal(size=400)
            frame["outperform_label"] = (frame["forward_return_pct"].rank(pct=True) >= 0.9).astype(int)
            frames.append(frame.assign(month=month, ticker=[f"T{k:03d}" for k in range(400)]))
        res = walk_forward_evaluate(pd.concat(frames, ignore_index=True))

        self.assertGreater(res.mean_auc, 0.6)  # looks like skill
        self.assertAlmostEqual(res.mean_auc, res.mean("auc", "volatility"), delta=0.02)
        self.assertGreater(res.mean("bottom_decile_share"), 0.15)  # losers too

    def test_summary_puts_the_volatility_line_next_to_the_model(self):
        metrics = {"auc": 0.65, "top_decile_precision": 0.22, "bottom_decile_share": 0.18, "excess_return_pct": 1.5}
        fold = FoldResult(
            month_list(1)[0], 12, 240, 20, 2, brier=0.09, volatility=RankingMetrics(**metrics), **metrics
        )
        result = WalkForwardResult([fold], pd.DataFrame(columns=PREDICTION_COLUMNS), [], 0.65, 0.22, 0.09, 0.1)
        lines = format_walk_forward_summary(result).splitlines()
        model = next(i for i, line in enumerate(lines) if line.startswith("  mean "))
        for line in lines[model:model + 2]:
            for text in ("auc=0.6500", "worst-decile share=0.1800", "extra return=+1.50%"):
                self.assertIn(text, line)
        self.assertIn("most volatile first", lines[model + 1])

    def test_the_monthly_dataset_keeps_the_forward_return(self):
        key = {"ticker": ["A", "B"], "month": [pd.Timestamp("2025-01-01")] * 2}
        features = pd.DataFrame({**key, **{f: [0.1, 0.2] for f in FEATURES}})
        labels = pd.DataFrame({**key, "forward_return_pct": [1.5, -2.0], "outperform_label": [1, 0]})
        with (
            patch.object(monthly_features, "fetch_monthly_features", return_value=features),
            patch.object(monthly_features, "fetch_monthly_labels", return_value=labels),
        ):
            merged = monthly_features.build_monthly_dataset(None, None)
        self.assertEqual(merged["forward_return_pct"].tolist(), [1.5, -2.0])


class TrainingScriptHook(unittest.TestCase):
    def run_main(self, dataset):
        """Run the script's main() on `dataset` with a mocked connection.
        Returns the saved ml_models.notes, the printed text and the spy on
        build_ranking_pipeline."""
        conn = MagicMock()
        printed = io.StringIO()
        with (
            patch.object(train_script, "get_connection", return_value=conn),
            patch.object(train_script, "build_monthly_dataset", return_value=dataset),
            patch.object(train_script, "build_ranking_pipeline", wraps=build_ranking_pipeline) as build,
            patch.object(sys, "argv", ["train_ml_ranking_model.py", "--as-of-date", "2025-04-30"]),
            contextlib.redirect_stdout(printed),
        ):
            train_script.main()

        cursor = conn.cursor.return_value.__enter__.return_value
        inserts = [c.args for c in cursor.execute.call_args_list if "INSERT INTO ml_models" in c.args[0]]
        self.assertEqual(len(inserts), 1)
        return inserts[0][1][-1], printed.getvalue(), build

    def test_main_records_the_out_of_sample_metrics_from_database_types(self):
        # psycopg2 returns NUMERIC as Decimal, NULL as None and DATE as
        # datetime.date, not the floats and Timestamps used above.
        ds = make_dataset(15, 20, seed=3)
        ds.loc[::7, "momentum_z"] = np.nan
        ds["forward_return_pct"] = np.linspace(-9.0, 9.0, len(ds)).round(4)
        from_db = ds.copy()
        from_db["month"] = ds["month"].dt.date
        for feature in [*FEATURES, "forward_return_pct"]:
            from_db[feature] = pd.Series(
                [None if pd.isna(v) else Decimal(str(v)) for v in ds[feature]], dtype=object
            )
        expected = walk_forward_evaluate(ds)

        notes, printed, build = self.run_main(from_db)

        # the shipped model comes from the same builder the evaluation uses
        build.assert_called_once_with()
        self.assertIn(f"oos_mean_auc={expected.mean_auc:.4f}", notes)
        self.assertIn(f"oos_pooled_auc={expected.pooled_auc:.4f}", notes)
        self.assertIn(f"oos_volatility_only_auc={expected.mean('auc', 'volatility'):.4f}", notes)
        self.assertIn(f"oos_mean_excess_return_pct={expected.mean('excess_return_pct'):.4f}", notes)
        self.assertIn(format_walk_forward_summary(expected), printed)

    def test_main_still_saves_the_model_when_history_is_too_short_to_evaluate(self):
        notes, printed, _ = self.run_main(make_dataset(6, 20))
        self.assertIn("train_accuracy=", notes)
        self.assertNotIn("oos_", notes)
        self.assertIn("no eligible folds", printed)


if __name__ == "__main__":
    unittest.main()
