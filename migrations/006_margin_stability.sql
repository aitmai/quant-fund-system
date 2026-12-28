-- DESIGN.md Quality = ROE, margin stability, debt/equity. Phase 1 schema
-- had no margin history, so scoring substituted earnings_variance (EPS
-- stdev). This adds the real input: trailing-4-quarter stdev of operating
-- margin (OperatingIncomeLoss / revenue), computed at ingestion from EDGAR
-- filed facts. NULL = unavailable (insufficient history / no revenue tag),
-- never imputed, matching the existing missing-data convention.
ALTER TABLE fundamentals ADD COLUMN IF NOT EXISTS margin_stability NUMERIC;
