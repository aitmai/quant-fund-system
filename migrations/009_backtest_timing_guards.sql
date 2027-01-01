-- Preserve the original translation in reports created before bilingual
-- descriptions were stored. Later edits must not rewrite a completed run.
UPDATE backtest_runs r
SET config_snapshot = r.config_snapshot || jsonb_build_object(
    'description_zh', r.config_snapshot->>'description',
    'description_en', s.description_en
)
FROM backtest_strategies s
WHERE r.strategy_id = s.id AND s.id = 'prior-top1'
  AND r.summary IS NOT NULL AND NOT (r.config_snapshot ? 'description_en')
  AND r.config_snapshot->>'description' = s.description_zh;

-- Older intraday trades have NULL timing columns. New fills must reference
-- a signal before their entry, including the sell side of multi-day trades.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='backtest_trades'::regclass
                   AND conname='backtest_fill_timing') THEN
        ALTER TABLE backtest_trades ADD CONSTRAINT backtest_fill_timing CHECK (
            (entry_date IS NULL AND signal_date IS NULL AND execution_time IS NULL)
            OR (entry_date IS NOT NULL AND signal_date IS NOT NULL AND execution_time IS NOT NULL
                AND signal_date < entry_date AND entry_date <= sim_date
                AND (side <> 'buy' OR entry_date = sim_date))
        );
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='backtest_portfolio_snapshots'::regclass
                   AND conname='backtest_prior_signal') THEN
        ALTER TABLE backtest_portfolio_snapshots ADD CONSTRAINT backtest_prior_signal
            CHECK (signal_date IS NULL OR signal_date < sim_date);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='backtest_daily_signals'::regclass
                   AND conname='backtest_training_cutoff') THEN
        ALTER TABLE backtest_daily_signals ADD CONSTRAINT backtest_training_cutoff
            CHECK (pick_rank IS NULL OR (label_end IS NOT NULL AND label_end < session_date));
    END IF;
END $$;
