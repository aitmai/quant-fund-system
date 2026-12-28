-- Quant Fund System — ml_models.model_spec / library_versions
-- 2026-12-28 — make the Stage 3 model auditable and version-independent.
--
-- Numbered 007 rather than 006 because PR #29 already claims
-- migrations/006_fundamentals_raw.sql. Renumber on merge if that PR does
-- not land first.
--
-- THE PROBLEM
-- 005_ml_models.sql calls model_blob "the source of truth" and labels
-- the stored coefficients "diagnostic/display only, NOT used for
-- inference". model_blob is a pickled sklearn Pipeline, which means the
-- artifact deciding every published rank is:
--
--   * readable only by Python with the exact scikit-learn build that
--     wrote it. Cross-version unpickling is explicitly unsupported
--     upstream: sklearn raises InconsistentVersionWarning -- a WARNING --
--     and the object may load with changed behaviour instead of failing,
--   * unauditable: you cannot read a pickle and see what the model does,
--   * undiffable: two retrains give you two opaque blobs.
--
-- requirements.txt pins every dependency precisely so that "different
-- segments [do not] train under subtly different library behavior,
-- silently breaking reproducibility". The pin protects TRAINING. Nothing
-- protects the stored model once the pin eventually moves -- and the
-- daily inference cron calls pickle.loads() with no version check at
-- all, while carefully validating feature_names one line above.
--
-- THE FIX
-- A Pipeline of SimpleImputer(median) -> StandardScaler ->
-- LogisticRegression is completely described by its fitted numbers:
-- four imputer medians, four scaler means, four scaler scales, four
-- coefficients, one intercept. Seventeen numbers for the four Stage 3
-- factors. Stored as JSON, the model becomes something a person can
-- read, diff between retrains, and publish next to the ranking it
-- produced -- which is what this project tells its readers it does.
--
-- model_blob is NOT dropped. This adds an auditable path beside it;
-- tests/test_model_spec.py pins the two to agree to floating-point
-- identity, and run_ml_ranking_cron.py falls back to the pickle for
-- rows written before this migration.
--
-- Run against Supabase Postgres AFTER 001-005. Idempotent.

ALTER TABLE ml_models
    ADD COLUMN IF NOT EXISTS model_spec      JSONB,
    ADD COLUMN IF NOT EXISTS library_versions JSONB;

COMMENT ON COLUMN ml_models.model_spec IS
    'Complete fitted parameters (imputer medians, scaler mean/scale, '
    'coefficients, intercept) plus spec_format_version. Sufficient to '
    'reproduce predict_proba without sklearn or the pickle — see '
    'src/scoring/model_spec.py. Preferred over model_blob at inference.';

COMMENT ON COLUMN ml_models.library_versions IS
    'Versions of scikit-learn, numpy and scipy at training time. Used to '
    'warn when model_blob is being unpickled by a different build than '
    'wrote it; irrelevant to the model_spec path, which does not depend '
    'on them.';

-- Existing rows keep model_spec NULL and fall back to the pickle. They
-- are deliberately NOT backfilled: deriving a spec would mean
-- unpickling them, which is the very operation whose trustworthiness is
-- in question here. Re-running scripts/train_ml_ranking_model.py writes
-- a spec for every model trained from now on; old rows stay readable
-- exactly as well as they are today, and no better.

CREATE INDEX IF NOT EXISTS idx_ml_models_spec_present
    ON ml_models ((model_spec IS NOT NULL), trained_at DESC);
