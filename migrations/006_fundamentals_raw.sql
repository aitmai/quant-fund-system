-- Quant Fund System — fundamentals_raw table for raw XBRL line items
-- aitmai | 2026-07-16 — the `fundamentals` table persists only the five
-- derived ratios (roe, ev_ebitda, fcf_yield, debt_equity,
-- earnings_variance), discarding the raw XBRL numbers they were computed
-- from. A batch of candidate ML features (size, operating margin,
-- asset turnover, capex intensity, FCF margin, ...) needs those raw line
-- items directly — the same 15 columns the offline experiment builds in
-- scripts/build_local_experiment_data.py::_extract_raw — so this table
-- persists them alongside the ratios during fundamentals ingestion from
-- SEC EDGAR companyfacts.
--
-- Same (ticker, report_date) grain as `fundamentals`: one row per report
-- period, upserted in place on re-runs (idempotent).
--
-- Run against Supabase Postgres AFTER 001-005. Idempotent.

CREATE TABLE IF NOT EXISTS fundamentals_raw (
    ticker               TEXT NOT NULL REFERENCES universe(ticker),
    report_date          DATE NOT NULL,
    net_income           NUMERIC,
    equity               NUMERIC,
    liabilities          NUMERIC,
    cash                 NUMERIC,
    operating_income     NUMERIC,
    depreciation         NUMERIC,
    interest_expense     NUMERIC,
    income_tax           NUMERIC,
    operating_cash_flow  NUMERIC,
    capex                NUMERIC,
    eps                  NUMERIC,
    revenue              NUMERIC,
    shares               NUMERIC,
    PRIMARY KEY (ticker, report_date)
);
