-- Quant Fund System — Phase 2 follow-up: per-factor decile ranks
-- Run once against Supabase Postgres, after 001_initial_schema.sql.
-- Idempotent: safe to re-run.
--
-- Why four new columns instead of filling factor_scores.decile_rank:
-- decile_rank is a single column, but DESIGN.md fix #5 removed the
-- fixed-weight composite it was presumably built around, so a single
-- decile has no defined meaning ("a decile of what?"). Each factor
-- instead gets its own sector-relative decile (1 = lowest score in the
-- sector, 10 = highest), computed in src/scoring/decile.py alongside
-- the existing sector-relative z-scores. The legacy decile_rank
-- column is left in place and left NULL, deliberately -- no composite
-- is reintroduced, and existing readers of that column are unaffected.
-- NULL in a *_decile column means exactly what NULL in the matching
-- *_z column means: the ticker has no score for that factor. No
-- imputation.

ALTER TABLE factor_scores
    ADD COLUMN IF NOT EXISTS momentum_decile INT CHECK (momentum_decile BETWEEN 1 AND 10),
    ADD COLUMN IF NOT EXISTS quality_decile  INT CHECK (quality_decile  BETWEEN 1 AND 10),
    ADD COLUMN IF NOT EXISTS value_decile    INT CHECK (value_decile    BETWEEN 1 AND 10),
    ADD COLUMN IF NOT EXISTS lowvol_decile   INT CHECK (lowvol_decile   BETWEEN 1 AND 10);
