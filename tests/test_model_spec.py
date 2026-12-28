"""Tests for src/scoring/model_spec.py.

The load-bearing test is round-trip identity: predictions rebuilt from
the spec must equal the fitted sklearn Pipeline's to floating-point
identity. If that holds on data with missing values, constant columns
and extreme logits, the spec is a complete description of the model and
the pickle is no longer the only readable copy.
"""

import unittest

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring.model_spec import (
    SPEC_FORMAT_VERSION,
    SpecError,
    describe_spec,
    extract_spec,
    predict_proba_from_spec,
    validate_spec,
)
from src.scoring.monthly_features import FEATURE_COLUMNS


def _fit(X, y):
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X, y)
    return pipeline


def _sample(n=400, seed=0, with_nans=True):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    # Label correlated with the factors so the fit is non-degenerate.
    logit = 0.9 * X["momentum_z"] - 0.6 * X["lowvol_z"] + 0.3 * X["value_z"]
    y = (logit > np.quantile(logit, 0.90)).astype(int)
    if with_nans:
        # Missing data is the norm here: the training script documents
        # momentum coverage at 376/501 tickers.
        mask = rng.random(X.shape) < 0.15
        X = X.mask(mask)
    return X, y


class TestRoundTripIdentity(unittest.TestCase):
    def test_spec_reproduces_sklearn_predictions_exactly(self):
        X, y = _sample()
        pipeline = _fit(X, y)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)

        from_sklearn = pipeline.predict_proba(X)[:, 1]
        from_spec = predict_proba_from_spec(spec, X[FEATURE_COLUMNS].values, FEATURE_COLUMNS)

        np.testing.assert_allclose(from_spec, from_sklearn, rtol=0, atol=1e-12)

    def test_identity_holds_across_several_fits(self):
        # One lucky seed proves little; the arithmetic must hold for any
        # fitted parameters.
        for seed in range(5):
            with self.subTest(seed=seed):
                X, y = _sample(seed=seed)
                pipeline = _fit(X, y)
                spec = extract_spec(pipeline, FEATURE_COLUMNS)
                np.testing.assert_allclose(
                    predict_proba_from_spec(spec, X[FEATURE_COLUMNS].values, FEATURE_COLUMNS),
                    pipeline.predict_proba(X)[:, 1],
                    rtol=0, atol=1e-12,
                )

    def test_identity_holds_for_rows_that_are_entirely_missing(self):
        # A ticker with no factor coverage at all still gets scored, via
        # the medians. The spec must agree with sklearn there too.
        X, y = _sample()
        pipeline = _fit(X, y)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)

        blank = pd.DataFrame([[np.nan] * len(FEATURE_COLUMNS)], columns=FEATURE_COLUMNS)
        np.testing.assert_allclose(
            predict_proba_from_spec(spec, blank.values, FEATURE_COLUMNS),
            pipeline.predict_proba(blank)[:, 1],
            rtol=0, atol=1e-12,
        )

    def test_identity_holds_when_a_feature_is_constant(self):
        # StandardScaler substitutes scale 1.0 for a zero-variance
        # column. The spec records that substitution rather than leaving
        # a zero behind for the reader to divide by.
        X, y = _sample(with_nans=False)
        X["quality_z"] = 3.0
        pipeline = _fit(X, y)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)

        self.assertNotIn(0.0, spec["scaler_scale"])
        np.testing.assert_allclose(
            predict_proba_from_spec(spec, X[FEATURE_COLUMNS].values, FEATURE_COLUMNS),
            pipeline.predict_proba(X)[:, 1],
            rtol=0, atol=1e-12,
        )

    def test_extreme_inputs_do_not_overflow(self):
        X, y = _sample()
        pipeline = _fit(X, y)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)

        wild = pd.DataFrame(
            [[1e6] * len(FEATURE_COLUMNS), [-1e6] * len(FEATURE_COLUMNS)],
            columns=FEATURE_COLUMNS,
        )
        with np.errstate(over="raise", invalid="raise"):
            probs = predict_proba_from_spec(spec, wild.values, FEATURE_COLUMNS)

        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        np.testing.assert_allclose(probs, pipeline.predict_proba(wild)[:, 1], rtol=0, atol=1e-12)


class TestSpecRefusesWhatItCannotDescribe(unittest.TestCase):
    """A spec that quietly omits a fitted step would rebuild a model that
    is subtly wrong rather than obviously broken. These pin the refusals."""

    def test_rejects_a_non_median_imputer(self):
        X, y = _sample()
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ])
        pipeline.fit(X, y)

        with self.assertRaises(SpecError) as ctx:
            extract_spec(pipeline, FEATURE_COLUMNS)
        self.assertIn("median", str(ctx.exception))

    def test_rejects_a_pipeline_missing_a_step(self):
        X, y = _sample(with_nans=False)
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ])
        pipeline.fit(X, y)

        with self.assertRaises(SpecError) as ctx:
            extract_spec(pipeline, FEATURE_COLUMNS)
        self.assertIn("imputer", str(ctx.exception))

    def test_rejects_a_feature_name_count_mismatch(self):
        X, y = _sample()
        pipeline = _fit(X, y)
        with self.assertRaises(SpecError):
            extract_spec(pipeline, FEATURE_COLUMNS[:2])

    def test_rejects_reordered_features_at_inference(self):
        # Coefficients are positional. Reordering silently scores the
        # wrong columns, which is the exact failure the feature_names
        # check in run_ml_ranking_cron.py exists to prevent -- the spec
        # enforces it rather than relying on the caller.
        X, y = _sample()
        spec = extract_spec(_fit(X, y), FEATURE_COLUMNS)
        reordered = list(reversed(FEATURE_COLUMNS))

        with self.assertRaises(SpecError) as ctx:
            predict_proba_from_spec(spec, X[FEATURE_COLUMNS].values, reordered)
        self.assertIn("positional", str(ctx.exception))

    def test_rejects_an_unknown_spec_format_version(self):
        X, y = _sample()
        spec = extract_spec(_fit(X, y), FEATURE_COLUMNS)
        spec["spec_format_version"] = SPEC_FORMAT_VERSION + 1

        with self.assertRaises(SpecError) as ctx:
            validate_spec(spec)
        self.assertIn("does not know", str(ctx.exception))

    def test_rejects_a_truncated_spec(self):
        X, y = _sample()
        spec = extract_spec(_fit(X, y), FEATURE_COLUMNS)
        spec["coefficients"] = spec["coefficients"][:-1]

        with self.assertRaises(SpecError):
            validate_spec(spec)

    def test_rejects_a_zero_scale(self):
        X, y = _sample()
        spec = extract_spec(_fit(X, y), FEATURE_COLUMNS)
        spec["scaler_scale"][0] = 0.0

        with self.assertRaises(SpecError):
            validate_spec(spec)


class TestSpecIsReadable(unittest.TestCase):
    def test_spec_is_json_serialisable(self):
        # It goes into a JSONB column and is meant to be read by people,
        # so numpy scalars must not leak into it.
        import json
        X, y = _sample()
        spec = extract_spec(_fit(X, y), FEATURE_COLUMNS)

        round_tripped = json.loads(json.dumps(spec))
        self.assertEqual(round_tripped, spec)
        self.assertEqual(len(json.dumps(spec)) < 2000, True, "a whole model should be a small document")

    def test_description_reads_strongest_factor_first(self):
        spec = {
            "spec_format_version": SPEC_FORMAT_VERSION,
            "model_type": "logistic_regression",
            "feature_names": ["momentum_z", "quality_z", "value_z", "lowvol_z"],
            "imputer_median": [0.0] * 4,
            "scaler_mean": [0.0] * 4,
            "scaler_scale": [1.0] * 4,
            "coefficients": [0.10, -0.90, 0.25, 0.40],
            "intercept": -2.0,
        }
        lines = describe_spec(spec)

        self.assertIn("quality_z", lines[1])    # |-0.90| is largest
        self.assertIn("lowers", lines[1])       # and it is negative
        self.assertIn("momentum_z", lines[-1])  # |0.10| is smallest


class TestSpecNeedsNoSklearn(unittest.TestCase):
    """The point of the spec is that scoring does not depend on sklearn.
    Asserting that inside this process is impossible -- the test suite
    imports sklearn -- so it runs in a subprocess with sklearn blocked at
    import. Verified once by hand and then made permanent: a future edit
    that reaches for sklearn inside model_spec would pass every other
    test in this file."""

    def test_scores_identically_with_sklearn_blocked_at_import(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile

        X, y = _sample(seed=11)
        pipeline = _fit(X, y)
        spec = extract_spec(pipeline, FEATURE_COLUMNS)
        expected = pipeline.predict_proba(X)[:, 1]

        with tempfile.TemporaryDirectory() as tmp:
            spec_path = os.path.join(tmp, "spec.json")
            x_path = os.path.join(tmp, "x.npy")
            exp_path = os.path.join(tmp, "expected.npy")
            with open(spec_path, "w", encoding="utf-8") as fh:
                json.dump(spec, fh)
            np.save(x_path, X[FEATURE_COLUMNS].values)
            np.save(exp_path, expected)

            child = f"""
import sys

class SklearnBlocker:
    # find_module was removed in 3.12; find_spec is the live API.
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "sklearn" or fullname.startswith("sklearn."):
            raise ImportError("blocked on purpose")
        return None

assert not any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
sys.meta_path.insert(0, SklearnBlocker())
try:
    import sklearn
    sys.exit("sklearn imported despite the blocker")
except ImportError:
    pass

import json
import numpy as np
from src.scoring.model_spec import predict_proba_from_spec

if any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules):
    sys.exit("importing model_spec pulled sklearn in")

spec = json.load(open({spec_path!r}, encoding="utf-8"))
got = predict_proba_from_spec(spec, np.load({x_path!r}), spec["feature_names"])
np.testing.assert_allclose(got, np.load({exp_path!r}), rtol=0, atol=1e-12)
print("OK")
"""
            result = subprocess.run(
                [sys.executable, "-c", child],
                cwd=os.getcwd(), capture_output=True, text=True, timeout=120,
            )

        self.assertEqual(
            result.returncode, 0,
            f"subprocess failed.\nstdout: {result.stdout}\nstderr: {result.stderr}",
        )
        self.assertIn("OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
