-- Existing rows remain readable. NULL audit fields identify legacy results.
ALTER TABLE ml_rankings
    ADD COLUMN IF NOT EXISTS label_end DATE,
    ADD COLUMN IF NOT EXISTS pick_rank INT,
    ADD COLUMN IF NOT EXISTS available INT;
ALTER TABLE job_runs ADD COLUMN IF NOT EXISTS scoring_info JSONB;

ALTER TABLE backtest_trades
    ADD COLUMN IF NOT EXISTS reference_price NUMERIC,
    ADD COLUMN IF NOT EXISTS slippage_cost NUMERIC,
    ADD COLUMN IF NOT EXISTS requested_qty NUMERIC;

CREATE UNIQUE INDEX IF NOT EXISTS ml_rank_by_run
    ON ml_rankings (score_date, run_id, pick_rank) WHERE pick_rank IS NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='ml_rankings'::regclass
                   AND conname='daily_rank_timing') THEN
        ALTER TABLE ml_rankings ADD CONSTRAINT daily_rank_timing CHECK (
            (pick_rank IS NULL AND label_end IS NULL AND available IS NULL)
            OR (pick_rank IS NOT NULL AND pick_rank > 0 AND available IS NOT NULL AND available BETWEEN 1 AND 4
                AND label_end IS NOT NULL AND label_end < date_trunc('month',score_date::timestamp)::date
                AND p_outperform IS NOT NULL AND p_outperform BETWEEN 0 AND 1));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='backtest_daily_signals'::regclass
                   AND conname='monthly_training_cutoff') THEN
        ALTER TABLE backtest_daily_signals ADD CONSTRAINT monthly_training_cutoff CHECK (
            pick_rank IS NULL OR (label_end IS NOT NULL AND
                label_end < date_trunc('month',session_date::timestamp)::date));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='backtest_trades'::regclass
                   AND conname='backtest_execution_costs') THEN
        ALTER TABLE backtest_trades ADD CONSTRAINT backtest_execution_costs CHECK (
            (reference_price IS NULL AND slippage_cost IS NULL AND requested_qty IS NULL)
            OR (reference_price IS NOT NULL AND reference_price > 0 AND slippage_cost IS NOT NULL
                AND slippage_cost >= 0 AND transaction_cost >= 0 AND requested_qty IS NOT NULL
                AND requested_qty >= quantity AND quantity > 0 AND price > 0
                AND signal_date IS NOT NULL AND entry_date IS NOT NULL));
    END IF;
END $$;
