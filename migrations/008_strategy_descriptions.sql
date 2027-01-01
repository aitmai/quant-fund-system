-- Keep original free text for legacy rows. New rows supply both languages.
ALTER TABLE backtest_strategies
    ALTER COLUMN description DROP NOT NULL,
    ADD COLUMN IF NOT EXISTS description_zh TEXT CHECK (length(trim(description_zh)) BETWEEN 1 AND 800),
    ADD COLUMN IF NOT EXISTS description_en TEXT CHECK (length(trim(description_en)) BETWEEN 1 AND 800);

UPDATE backtest_strategies
SET description_zh = description,
    description_en = 'Buy the previous session’s highest-ranked stock at the open and sell at the close. No overnight positions.'
WHERE id = 'prior-top1' AND description_en IS NULL;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = 'backtest_strategies'::regclass
                   AND conname = 'strategy_has_description') THEN
        ALTER TABLE backtest_strategies ADD CONSTRAINT strategy_has_description
            CHECK (description IS NOT NULL OR (description_zh IS NOT NULL AND description_en IS NOT NULL));
    END IF;
END $$;
