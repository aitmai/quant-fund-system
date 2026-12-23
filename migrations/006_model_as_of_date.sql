-- Quant Fund System — record what date each Stage 3 model was trained AS OF.
--
-- trained_at says when the training script ran. A retrain with a past
-- --as-of-date gets today's trained_at, so ordering by it made a research
-- model from 2025 the "latest" one and the daily ranking picked it up.
--
-- Older rows stay NULL; run_ml_ranking_cron.py falls back to trained_at's
-- date for them. If a past --as-of-date was ever used before this
-- migration, set trained_as_of on that row by hand (the date is part of
-- model_version: logreg-<as_of_date>-<id>).
--
-- Run against Supabase Postgres AFTER 001-005. Idempotent.

ALTER TABLE ml_models ADD COLUMN IF NOT EXISTS trained_as_of DATE;
