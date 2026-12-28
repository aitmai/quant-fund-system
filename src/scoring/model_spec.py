"""Stage 3 model as a specification, not a binary — DESIGN.md §3 Stage 3.

WHY THIS EXISTS
ml_models.model_blob holds a pickled sklearn Pipeline, and
migrations/005_ml_models.sql names it "the source of truth", demoting
the stored coefficients to "diagnostic/display only". That makes the
artifact deciding each published rank:

  - unreadable without Python and the exact scikit-learn build it was
    written by (pickle compatibility across versions is explicitly
    unsupported upstream; sklearn raises InconsistentVersionWarning, a
    WARNING, and the object may load with changed behaviour rather than
    fail),
  - unauditable: you cannot read a pickle and see what the model does,
  - undiffable: two retrains produce two opaque blobs.

requirements.txt pins every dependency precisely so that "different
segments [do not] train under subtly different library behavior,
silently breaking reproducibility". The pickle is the hole in that
argument: the pin protects training, nothing protects the stored model
when the pin eventually moves.

WHAT THIS DOES
A Pipeline of SimpleImputer(median) -> StandardScaler ->
LogisticRegression is completely described by its fitted numbers. For
the four Stage 3 factors that is seventeen of them: 4 imputer medians,
4 scaler means, 4 scaler scales, 4 coefficients, 1 intercept.

extract_spec() pulls those out; predict_proba_from_spec() applies them
in plain NumPy. The arithmetic is sklearn's own, written out:

    x        = where(isnan(x), median, x)      # SimpleImputer(median)
    z        = (x - mean) / scale              # StandardScaler
    p(1 | x) = 1 / (1 + exp(-(z . coef + b)))  # LogisticRegression

Inference therefore needs no sklearn, no pickle, and no particular
library version. The spec is JSON: it can be read, diffed between
retrains, checked into a notebook, or published next to the ranking it
produced — which is what this project tells its readers it does.

The pickle is kept. This adds an auditable path and a version guard; it
does not take the existing one away, and tests pin the two to agree to
floating-point identity.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np

# Bumped only when the spec's SHAPE changes, never when a model is
# retrained. Lets a reader refuse a spec written by a future, unknown
# layout instead of silently misreading its numbers.
SPEC_FORMAT_VERSION = 1

SUPPORTED_MODEL_TYPE = "logistic_regression"


class SpecError(ValueError):
    """The spec cannot be trusted to reproduce the model it describes."""


def extract_spec(pipeline, feature_names: Sequence[str]) -> Dict:
    """Reduce a fitted Pipeline to the numbers that define it.

    Deliberately strict: every step is looked up by its expected name and
    checked, because a spec that silently omits a fitted step would
    reconstruct a model that is subtly WRONG rather than obviously
    broken — the worst failure available here. Better to refuse to write
    a spec than to write one that cannot be trusted.
    """
    steps = dict(pipeline.named_steps)
    missing = {"imputer", "scaler", "classifier"} - steps.keys()
    if missing:
        raise SpecError(f"pipeline is missing expected step(s): {sorted(missing)}")

    imputer, scaler, clf = steps["imputer"], steps["scaler"], steps["classifier"]

    strategy = getattr(imputer, "strategy", None)
    if strategy != "median":
        raise SpecError(
            f"imputer strategy is {strategy!r}; this spec format records medians only. "
            f"Bump SPEC_FORMAT_VERSION and extend the format before changing the strategy."
        )
    if getattr(clf, "coef_", None) is None or clf.coef_.shape[0] != 1:
        raise SpecError("expected a fitted binary LogisticRegression (one row of coefficients)")

    n = len(feature_names)
    for label, values in (
        ("imputer.statistics_", imputer.statistics_),
        ("scaler.mean_", scaler.mean_),
        ("scaler.scale_", scaler.scale_),
        ("classifier.coef_[0]", clf.coef_[0]),
    ):
        if len(values) != n:
            raise SpecError(f"{label} has {len(values)} entries, expected {n} for {list(feature_names)}")

    # A zero scale would make reconstruction divide by zero where sklearn
    # substitutes 1.0 for a constant feature. Normalise it here so the
    # spec is self-contained rather than relying on the reader to know
    # that convention.
    scales = [1.0 if s == 0 else float(s) for s in scaler.scale_]

    return {
        "spec_format_version": SPEC_FORMAT_VERSION,
        "model_type": SUPPORTED_MODEL_TYPE,
        "feature_names": list(feature_names),
        "imputer_median": [float(v) for v in imputer.statistics_],
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": scales,
        "coefficients": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
    }


def validate_spec(spec: Dict, feature_names: Optional[Sequence[str]] = None) -> None:
    """Raise unless the spec is complete, self-consistent, and (when
    feature_names is given) describes the features about to be fed to
    it."""
    if not isinstance(spec, dict):
        raise SpecError(f"spec must be a dict, got {type(spec).__name__}")

    got = spec.get("spec_format_version")
    if got != SPEC_FORMAT_VERSION:
        raise SpecError(
            f"spec_format_version {got!r} != {SPEC_FORMAT_VERSION}; this reader does not know "
            f"that layout. Refusing rather than guessing at its numbers."
        )
    if spec.get("model_type") != SUPPORTED_MODEL_TYPE:
        raise SpecError(f"unsupported model_type {spec.get('model_type')!r}")

    required = ("feature_names", "imputer_median", "scaler_mean", "scaler_scale", "coefficients")
    for key in required:
        if not isinstance(spec.get(key), list):
            raise SpecError(f"spec is missing list field {key!r}")
    if not isinstance(spec.get("intercept"), (int, float)):
        raise SpecError("spec is missing a numeric 'intercept'")

    n = len(spec["feature_names"])
    for key in required[1:]:
        if len(spec[key]) != n:
            raise SpecError(
                f"spec field {key!r} has {len(spec[key])} entries but there are {n} feature_names"
            )
    if any(s == 0 for s in spec["scaler_scale"]):
        raise SpecError("spec contains a zero scaler_scale, which would divide by zero")

    if feature_names is not None and list(feature_names) != spec["feature_names"]:
        raise SpecError(
            f"spec was fitted on {spec['feature_names']} but inference is about to pass "
            f"{list(feature_names)} — coefficients are positional, so this would silently "
            f"score the wrong columns"
        )


def predict_proba_from_spec(spec: Dict, X, feature_names: Optional[Sequence[str]] = None):
    """P(outperform) per row, from the spec alone.

    X is anything array-like with one column per feature in
    spec["feature_names"] order — a DataFrame's values, a list of lists.
    NaN is imputed, exactly as SimpleImputer(median) would.
    """
    validate_spec(spec, feature_names)

    x = np.asarray(X, dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    n = len(spec["feature_names"])
    if x.shape[1] != n:
        raise SpecError(f"X has {x.shape[1]} columns, expected {n}")

    median = np.asarray(spec["imputer_median"], dtype=float)
    x = np.where(np.isnan(x), median, x)

    z = (x - np.asarray(spec["scaler_mean"], dtype=float)) / np.asarray(spec["scaler_scale"], dtype=float)
    logit = z @ np.asarray(spec["coefficients"], dtype=float) + float(spec["intercept"])

    # Branch on the sign so the exponential never overflows for large
    # |logit|; both branches are the same function, written to keep the
    # argument of exp negative.
    out = np.empty_like(logit)
    pos, neg = logit >= 0, logit < 0
    out[pos] = 1.0 / (1.0 + np.exp(-logit[pos]))
    exp_l = np.exp(logit[neg])
    out[neg] = exp_l / (1.0 + exp_l)
    return out


def describe_spec(spec: Dict) -> List[str]:
    """The model in words, for the job log and for anyone asking what is
    behind a rank. Reads top-down by absolute influence, which is the
    order a person actually wants."""
    validate_spec(spec)
    pairs = sorted(
        zip(spec["feature_names"], spec["coefficients"]),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    lines = [f"logistic_regression on {len(pairs)} standardised factors, "
             f"intercept {spec['intercept']:+.4f}"]
    for name, weight in pairs:
        direction = "raises" if weight > 0 else "lowers"
        lines.append(f"  {name:<12} {weight:+.4f}  (one standard deviation above average "
                     f"{direction} the odds of outperforming)")
    return lines
