-- earnings_variance is now relative to EPS size. Clear the old dollar values
-- and re-queue every ticker so the two scales never mix.
BEGIN;

UPDATE fundamentals SET earnings_variance = NULL;

UPDATE ingestion_state
SET fetch_status = 'pending', retry_count = 0
WHERE data_type = 'fundamentals';

COMMIT;
