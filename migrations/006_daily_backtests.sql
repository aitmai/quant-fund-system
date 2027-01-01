-- Apply once to an existing project. No changes to live signals, trades or positions.
CREATE TABLE IF NOT EXISTS backtest_strategies (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) BETWEEN 1 AND 80),
    description TEXT NOT NULL CHECK (length(trim(description)) BETWEEN 1 AND 800),
    pick_rank INTEGER NOT NULL CHECK (pick_rank BETWEEN 1 AND 100),
    allocation_pct NUMERIC NOT NULL CHECK (allocation_pct > 0 AND allocation_pct <= 100),
    min_probability_pct NUMERIC NOT NULL CHECK (min_probability_pct BETWEEN 0 AND 100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE backtest_strategies ADD COLUMN IF NOT EXISTS trend_filter BOOLEAN NOT NULL DEFAULT FALSE;

INSERT INTO backtest_strategies (id, name, description, pick_rank, allocation_pct, min_probability_pct)
VALUES ('prior-top1', '昨日第一名 · 开盘买入收盘卖出',
        '每天只买入上一个交易日机器学习排名第一的股票，当日开盘买入、收盘清仓，不隔夜持仓。', 1, 100, 0)
ON CONFLICT DO NOTHING;

-- Retain each simulated session's features, score and training cutoff for audit.
CREATE TABLE IF NOT EXISTS backtest_daily_signals (
    backtest_id TEXT NOT NULL REFERENCES backtest_runs(backtest_id),
    session_date DATE NOT NULL,
    ticker TEXT NOT NULL,
    open_price NUMERIC, close_price NUMERIC,
    momentum_z DOUBLE PRECISION, quality_z DOUBLE PRECISION,
    value_z DOUBLE PRECISION, lowvol_z DOUBLE PRECISION,
    probability DOUBLE PRECISION CHECK (probability BETWEEN 0 AND 1),
    pick_rank INTEGER,
    label_end DATE,
    model_ref TEXT,
    PRIMARY KEY (backtest_id, session_date, ticker),
    UNIQUE (backtest_id, session_date, pick_rank),
    CHECK (label_end IS NULL OR label_end < session_date),
    CHECK ((pick_rank IS NULL) = (probability IS NULL))
);

ALTER TABLE backtest_runs ADD COLUMN IF NOT EXISTS strategy_id TEXT REFERENCES backtest_strategies(id);
ALTER TABLE backtest_daily_signals ADD COLUMN IF NOT EXISTS above_ma20 BOOLEAN;
ALTER TABLE backtest_runs ADD COLUMN IF NOT EXISTS summary JSONB;
ALTER TABLE backtest_portfolio_snapshots ADD COLUMN IF NOT EXISTS signal_date DATE;
ALTER TABLE backtest_portfolio_snapshots ADD COLUMN IF NOT EXISTS signal_ticker TEXT;
ALTER TABLE backtest_portfolio_snapshots ADD COLUMN IF NOT EXISTS signal_probability DOUBLE PRECISION;
ALTER TABLE backtest_portfolio_snapshots ADD COLUMN IF NOT EXISTS skip_reason TEXT;
