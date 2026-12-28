"""Tests for _load_latest_model() in scripts/run_ml_ranking_cron.py.

Covers the choice between the readable spec and the pickle, and the
warnings on the pickle path. The spec path is the one that matters: it
needs no sklearn and no particular library version, so it is what makes
a published rank reproducible.
"""

import importlib.util
import io
import json
import pickle
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
_spec = importlib.util.spec_from_file_location(
    "run_ml_ranking_cron", "scripts/run_ml_ranking_cron.py"
)
run_ml_ranking_cron = importlib.util.module_from_spec(_spec)
sys.modules["run_ml_ranking_cron"] = run_ml_ranking_cron
_spec.loader.exec_module(run_ml_ranking_cron)

from src.scoring.model_spec import SpecError, extract_spec
from src.scoring.monthly_features import FEATURE_COLUMNS


def _fitted_pipeline(seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = (X["momentum_z"] > X["momentum_z"].quantile(0.90)).astype(int)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X, y)
    return pipeline, X


def _cursor_returning(row):
    cur = MagicMock()
    cur.fetchone.return_value = row
    return cur


class TestModelSourceSelection(unittest.TestCase):
    def test_prefers_the_spec_when_one_is_stored(self):
        pipeline, X = _fitted_pipeline()
        spec = extract_spec(pipeline, FEATURE_COLUMNS)
        cur = _cursor_returning((
            "logreg-test", b"NOT-A-VALID-PICKLE", FEATURE_COLUMNS,
            json.dumps(spec), json.dumps({"scikit-learn": "0.0.0"}),
        ))

        out = io.StringIO()
        with redirect_stdout(out):
            version, predict, coefficients, source = run_ml_ranking_cron._load_latest_model(cur)

        self.assertEqual(source, "model_spec")
        self.assertEqual(version, "logreg-test")
        # The blob here is deliberately unpicklable: reaching for it at
        # all would raise, so a passing test proves it was not touched.
        np.testing.assert_allclose(
            predict(X[FEATURE_COLUMNS]), pipeline.predict_proba(X)[:, 1], rtol=0, atol=1e-12
        )
        self.assertEqual(set(coefficients), set(FEATURE_COLUMNS))

    def test_falls_back_to_the_pickle_for_rows_written_before_migration_007(self):
        pipeline, X = _fitted_pipeline()
        cur = _cursor_returning((
            "logreg-legacy", pickle.dumps(pipeline), FEATURE_COLUMNS, None, None,
        ))

        err = io.StringIO()
        with redirect_stderr(err):
            _, predict, _, source = run_ml_ranking_cron._load_latest_model(cur)

        self.assertEqual(source, "model_blob (pickle)")
        np.testing.assert_allclose(
            predict(X[FEATURE_COLUMNS]), pipeline.predict_proba(X)[:, 1], rtol=0, atol=1e-12
        )
        self.assertIn("predates migration 007", err.getvalue())

    def test_spec_path_produces_the_same_scores_as_the_pickle_path(self):
        # The two paths must be interchangeable, or switching to the spec
        # would quietly change the published ranking.
        pipeline, X = _fitted_pipeline(seed=3)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)

        _, via_spec, _, _ = run_ml_ranking_cron._load_latest_model(_cursor_returning(
            ("v", b"unused", FEATURE_COLUMNS, json.dumps(spec), None)
        ))
        with redirect_stderr(io.StringIO()):
            _, via_pickle, _, _ = run_ml_ranking_cron._load_latest_model(_cursor_returning(
                ("v", pickle.dumps(pipeline), FEATURE_COLUMNS, None, None)
            ))

        np.testing.assert_allclose(
            via_spec(X[FEATURE_COLUMNS]), via_pickle(X[FEATURE_COLUMNS]), rtol=0, atol=1e-12
        )


class TestPicklePathWarnings(unittest.TestCase):
    def test_warns_when_the_running_build_differs_from_the_training_build(self):
        pipeline, _ = _fitted_pipeline()
        cur = _cursor_returning((
            "logreg-drift", pickle.dumps(pipeline), FEATURE_COLUMNS, None,
            json.dumps({"scikit-learn": "0.1.2", "numpy": "0.0.1", "scipy": "0.0.2"}),
        ))

        err = io.StringIO()
        with redirect_stderr(err):
            run_ml_ranking_cron._load_latest_model(cur)

        message = err.getvalue()
        self.assertIn("different build", message)
        self.assertIn("scikit-learn", message)
        self.assertIn("0.1.2", message)

    def test_quiet_when_the_build_matches(self):
        import numpy
        import scipy
        import sklearn

        pipeline, _ = _fitted_pipeline()
        cur = _cursor_returning((
            "logreg-same", pickle.dumps(pipeline), FEATURE_COLUMNS, None,
            json.dumps({
                "scikit-learn": sklearn.__version__,
                "numpy": numpy.__version__,
                "scipy": scipy.__version__,
            }),
        ))

        err = io.StringIO()
        with redirect_stderr(err):
            run_ml_ranking_cron._load_latest_model(cur)

        self.assertEqual(err.getvalue(), "")


class TestLoaderRefusals(unittest.TestCase):
    def test_a_spec_fitted_on_different_features_is_refused_not_scored(self):
        # feature_names on the row still matches, so the existing guard
        # passes -- but the SPEC was fitted on a different order.
        # Coefficients are positional, so scoring anyway would rank on
        # the wrong columns.
        pipeline, _ = _fitted_pipeline()
        spec = extract_spec(pipeline, list(reversed(FEATURE_COLUMNS)))
        cur = _cursor_returning(
            ("logreg-mismatch", b"unused", FEATURE_COLUMNS, json.dumps(spec), None)
        )

        with self.assertRaises(SpecError):
            run_ml_ranking_cron._load_latest_model(cur)

    def test_feature_name_drift_on_the_row_still_exits(self):
        # Pre-existing behaviour, preserved.
        pipeline, _ = _fitted_pipeline()
        cur = _cursor_returning((
            "logreg-old", pickle.dumps(pipeline), ["momentum_z"], None, None,
        ))

        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            run_ml_ranking_cron._load_latest_model(cur)

    def test_no_model_at_all_exits(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            run_ml_ranking_cron._load_latest_model(_cursor_returning(None))


if __name__ == "__main__":
    unittest.main()
