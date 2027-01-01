-- Quant Fund System — splits and cash dividends in corporate_actions
--
-- corporate_actions was designed for mergers, spinoffs, delistings and
-- bankruptcies (DESIGN.md §6.6, fix #8). Splits and dividends are far more
-- common and also change what the fund owns without a trade, so they are
-- stored in the same table.
--
-- split_ratio is new shares per old share (10 for 10:1, 0.125 for 1:8).
-- cash_per_share is the amount paid at the time, before tax, NOT adjusted
-- for later splits.
--
-- Run against Supabase Postgres AFTER 001-005. Idempotent.

ALTER TABLE corporate_actions ADD COLUMN IF NOT EXISTS split_ratio NUMERIC;
ALTER TABLE corporate_actions ADD COLUMN IF NOT EXISTS cash_per_share NUMERIC;

ALTER TABLE corporate_actions DROP CONSTRAINT IF EXISTS corporate_actions_action_type_check;
ALTER TABLE corporate_actions ADD CONSTRAINT corporate_actions_action_type_check
    CHECK (action_type IN ('merger', 'spinoff', 'delisting', 'bankruptcy', 'split', 'cash_dividend'));

-- A split or dividend without its number would silently count as nothing.
ALTER TABLE corporate_actions DROP CONSTRAINT IF EXISTS corporate_actions_amount_check;
ALTER TABLE corporate_actions ADD CONSTRAINT corporate_actions_amount_check CHECK (
    (action_type <> 'split' OR COALESCE(split_ratio, 0) > 0)
    AND (action_type <> 'cash_dividend' OR COALESCE(cash_per_share, 0) > 0)
);

-- One event of each kind per ticker and day, so a dividend can't be paid twice.
CREATE UNIQUE INDEX IF NOT EXISTS idx_corporate_actions_event
    ON corporate_actions (ticker, action_date, action_type);
