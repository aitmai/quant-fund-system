-- Quant Fund System — one meaning for price_history.close, plus stock splits
--
-- Market cap is price x shares, so both must be on the same side of every
-- split. Before this, `close` was split-adjusted when Yahoo served a row and
-- as-traded when Tiingo did, and nothing recorded which.
--
-- Additive only: no existing row is changed or deleted. Idempotent.
-- Run against Supabase Postgres AFTER 001-005 and BEFORE deploying the code
-- that uses it. See README, "Prices and splits", for the existing rows.

-- Give up instead of queueing behind a long query, which would block every
-- read of price_history too. If it times out, run it again.
BEGIN;
SET LOCAL lock_timeout = '3s';

-- TRUE: open/high/low/close/volume are what actually traded that day.
-- NULL: stored before this migration, so the convention is unknown and the
--       row is not used for market cap.
ALTER TABLE price_history ADD COLUMN IF NOT EXISTS close_as_traded BOOLEAN;

-- ratio is new shares per old share: 10 for 10-for-1, 0.2 for 1-for-5.
-- ex_date is the first day the stock trades at the new price. Spin-offs are
-- not splits (they don't change the share count) and are not stored here.
CREATE TABLE IF NOT EXISTS stock_splits (
    ticker   TEXT NOT NULL REFERENCES universe(ticker),
    ex_date  DATE NOT NULL,
    ratio    NUMERIC NOT NULL CHECK (ratio > 0),
    PRIMARY KEY (ticker, ex_date)
);

COMMIT;
