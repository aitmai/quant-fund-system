-- Old strategies keep their original same-day open-to-close behavior.
ALTER TABLE backtest_strategies
    ADD COLUMN IF NOT EXISTS signal_rule TEXT NOT NULL DEFAULT 'previous_ml'
        CHECK (signal_rule IN ('previous_ml', 'confirmed_ml')),
    ADD COLUMN IF NOT EXISTS entry_time TEXT NOT NULL DEFAULT 'open'
        CHECK (entry_time IN ('open', 'close')),
    ADD COLUMN IF NOT EXISTS exit_time TEXT NOT NULL DEFAULT 'close'
        CHECK (exit_time IN ('open', 'close')),
    ADD COLUMN IF NOT EXISTS holding_days INTEGER NOT NULL DEFAULT 0
        CHECK (holding_days > 0 OR (holding_days = 0 AND entry_time = 'open' AND exit_time = 'close'));

-- Entry date identifies a position because at most one new position opens each session.
ALTER TABLE backtest_trades
    ADD COLUMN IF NOT EXISTS entry_date DATE,
    ADD COLUMN IF NOT EXISTS signal_date DATE,
    ADD COLUMN IF NOT EXISTS execution_time TEXT CHECK (execution_time IN ('open', 'close'));

ALTER TABLE backtest_portfolio_snapshots
    ADD COLUMN IF NOT EXISTS held_ticker TEXT,
    ADD COLUMN IF NOT EXISTS held_qty NUMERIC;

CREATE INDEX IF NOT EXISTS idx_backtest_trade_entry ON backtest_trades (backtest_id, entry_date);
