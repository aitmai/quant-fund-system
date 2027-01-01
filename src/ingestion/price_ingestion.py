"""
Price ingestion — backfill then maintenance (DESIGN.md §5).

Single code path for both phases, per the design: whether a ticker is in
"backfill" or "maintenance" mode falls out of its ingestion_state row,
not a separate branch of code.
  - Never attempted (last_fetched_date IS NULL)      -> full backfill fetch
  - pending/failed with retry_count < 3               -> retry (backfill or a
                                                         previously-failed maintenance fetch)
  - complete but missing the latest closed session  -> incremental maintenance fetch
Newly added tickers (from universe sync) automatically re-enter backfill,
since they get a fresh ingestion_state row with no last_fetched_date.
"""

import os
import sys
import time
from math import isfinite
from datetime import date, timedelta

from . import budget
from ..scoring.market import closed_session
from ..providers.price_provider_base import AllProvidersUnavailableError, PriceProviderError
from ..providers.provider_factory import fetch_with_fallback

DEFAULT_BACKFILL_YEARS = int(os.environ.get("PRICE_BACKFILL_YEARS", "3"))
MAX_RETRY_COUNT = 3
# yfinance has no published rate limit, but hammering hundreds of tickers
# back to back with zero pacing reliably trips Yahoo's throttling — it
# comes back as an empty response body, which yfinance/json surfaces as
# "Expecting value: line 1 column 1 (char 0)". That's NOT the same thing
# as a bad/delisted ticker (BLDR, BKNG, TSCO, HOOD etc. are all real,
# currently-listed large caps) — the fix is pacing requests, not excluding
# tickers. Default is deliberately small: even at 0.5s/ticker, 400
# tickers/day only adds ~3-4 minutes to a daily cron run.
REQUEST_DELAY_SECONDS = float(os.environ.get("PRICE_REQUEST_DELAY_SECONDS", "0.5"))
# If this many tickers in a row ALL fail (both providers exhausted — see
# provider_factory.py's own circuit breaker for Tiingo specifically), that's
# no longer "a few bad tickers," it's Yahoo broadly throttling this session
# for everything. Once that happens, every remaining ticker this run is
# essentially guaranteed to fail too — continuing just burns CI minutes (or
# your patience) for nothing. Stop early; retry_count/fetch_status already
# ensures these get picked up again on the next scheduled run.
MAX_CONSECUTIVE_FAILURES = int(os.environ.get("PRICE_MAX_CONSECUTIVE_FAILURES", "15"))


def seed_new_tickers(conn):
    """Ensure every active universe ticker has a price ingestion_state row.
    New tickers (freshly added by universe sync) land here with no
    last_fetched_date, which is exactly what routes them into backfill."""
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_state (ticker, data_type, fetch_status, priority_rank)
                SELECT u.ticker, 'price', 'pending', 100
                FROM universe u
                WHERE u.is_active = TRUE
                ON CONFLICT (ticker, data_type) DO NOTHING
                """
            )


# CONFIRMED (2026-07-14): the ORIGINAL query below permanently excludes a
# ticker the moment retry_count reaches MAX_RETRY_COUNT — fetch_status
# flips to 'failed', and at that point NEITHER clause is ever true again
# (retry_count < 3 fails; fetch_status = 'complete' fails). That ticker
# would then be skipped by every future cron run FOREVER, with no
# built-in recovery — the only way out was manually resetting it via SQL.
# FAILED_RETRY_COOLDOWN_DAYS adds a third path: a 'failed' ticker becomes
# eligible again after this many days, regardless of retry_count. This
# doesn't retry it every run (that would just re-burn the same 3 attempts
# instantly) — it gives genuinely-broken tickers periodic re-checks
# instead of a life sentence, while still not hammering them constantly.
FAILED_RETRY_COOLDOWN_DAYS = int(os.environ.get("PRICE_FAILED_RETRY_COOLDOWN_DAYS", "14"))


def get_candidates(conn, limit: int, as_of=None):
    as_of = as_of or closed_session()
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.ticker,
                       CASE WHEN s.fetch_status = 'pending' AND s.retry_count = 0
                            THEN NULL ELSE p.date END AS last_bar,
                       s.retry_count
                FROM ingestion_state s
                JOIN universe u ON u.ticker = s.ticker AND u.is_active = TRUE
                LEFT JOIN LATERAL (
                    SELECT date FROM price_history
                    WHERE ticker = s.ticker AND date <= %s
                      AND close > 0 AND close < 'Infinity'::numeric
                      AND (volume IS NULL OR volume > 0)
                    ORDER BY date DESC LIMIT 1
                ) p ON TRUE
                WHERE s.data_type = 'price'
                  AND (
                        (s.fetch_status IN ('pending', 'failed') AND s.retry_count < %s)
                     OR (s.fetch_status = 'complete' AND p.date IS DISTINCT FROM %s)
                     OR (s.fetch_status = 'failed' AND s.last_attempt_at < NOW() - INTERVAL '%s days')
                  )
                ORDER BY s.priority_rank ASC, s.last_attempt_at ASC NULLS FIRST
                LIMIT %s
                """,
                (as_of, MAX_RETRY_COUNT, as_of, FAILED_RETRY_COOLDOWN_DAYS, limit),
            )
            return cur.fetchall()


def upsert_price_bars(conn, bars):
    if not bars:
        return
    with conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO price_history (ticker, date, open, high, low, close, volume, adj_close)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (ticker, date) DO UPDATE SET
                    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                    close = EXCLUDED.close, volume = EXCLUDED.volume, adj_close = EXCLUDED.adj_close
                """,
                [(b.ticker, b.date, b.open, b.high, b.low, b.close, b.volume, b.adj_close) for b in bars],
            )


def mark_success(conn, ticker: str, as_of: date, provider_name: str):
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_state
                SET last_fetched_date = %s, fetch_status = 'complete',
                    last_attempt_at = NOW(), retry_count = 0, last_provider_used = %s
                WHERE ticker = %s AND data_type = 'price'
                """,
                (as_of, provider_name, ticker),
            )


def mark_failure(conn, ticker: str, retry_count: int):
    new_retry_count = retry_count + 1
    new_status = "failed" if new_retry_count >= MAX_RETRY_COUNT else "pending"
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_state
                SET retry_count = %s, fetch_status = %s, last_attempt_at = NOW()
                WHERE ticker = %s AND data_type = 'price'
                """,
                (new_retry_count, new_status, ticker),
            )


def run(conn, job=None) -> dict:
    """Process as many tickers as today's budget allows. Returns summary counts."""
    seed_new_tickers(conn)

    tickers_remaining, reason = budget.remaining_ticker_budget(conn, "price")
    if tickers_remaining <= 0:
        msg = f"Price ingestion skipped: {reason}"
        print(msg, file=sys.stderr)
        if job:
            job.note(msg)
        return {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "skipped_reason": reason,
            "stopped_early_reason": "",
        }

    as_of = closed_session()
    candidates = get_candidates(conn, tickers_remaining, as_of)
    succeeded = 0
    failed = 0
    consecutive_failures = 0
    stopped_early_reason = ""

    for ticker, last_fetched_date, retry_count in candidates:
        start_date = (
            last_fetched_date + timedelta(days=1)
            if last_fetched_date
            else as_of - timedelta(days=365 * DEFAULT_BACKFILL_YEARS)
        )
        if start_date > as_of:
            # Already caught up (e.g. ran twice same day) — nothing to do, mark complete.
            mark_success(conn, ticker, as_of, "n/a")
            consecutive_failures = 0
            continue

        try:
            bars, provider_used = fetch_with_fallback(conn, ticker, start_date, as_of)
            # Providers may return an unfinished session or a truncated range.
            # Keep valid history and retry a missing last session on the next run.
            bars = [b for b in bars if b.ticker == ticker and start_date <= b.date <= as_of]
            upsert_price_bars(conn, bars)
            if not any(b.date == as_of and b.close is not None and isfinite(b.close)
                       and b.close > 0 and (b.volume is None or b.volume > 0) for b in bars):
                raise PriceProviderError(f"Missing closing quote for {as_of}")
            mark_success(conn, ticker, as_of, provider_used)
            budget.record_usage(conn, "price", calls=1)
            succeeded += 1
            consecutive_failures = 0
        except AllProvidersUnavailableError as exc:
            # Every provider was already circuit-broken BEFORE we even
            # tried this ticker — no HTTP call was actually made, so this
            # isn't this ticker's failure and shouldn't cost it a
            # retry_count or a budget call. Every remaining candidate this
            # run would fail identically, so stop now instead of grinding
            # through the rest one guaranteed-wasted iteration at a time.
            print(f"INFO: {ticker} skipped — {exc}", file=sys.stderr)
            stopped_early_reason = (
                f"All configured price providers are unavailable this run "
                f"({exc}). Stopping immediately — remaining tickers were left "
                f"untouched (no retry_count penalty) and will retry on the "
                f"next scheduled run."
            )
            print(f"WARNING: {stopped_early_reason}", file=sys.stderr)
            break
        except PriceProviderError as exc:
            print(f"ERROR: price fetch failed for {ticker}: {exc}", file=sys.stderr)
            mark_failure(conn, ticker, retry_count)
            budget.record_usage(conn, "price", calls=1)  # the attempt still cost a call
            failed += 1
            consecutive_failures += 1

            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                stopped_early_reason = (
                    f"{consecutive_failures} consecutive failures — likely broad provider "
                    f"throttling, not bad tickers. Stopping early; remaining tickers will "
                    f"retry on the next scheduled run."
                )
                print(f"WARNING: {stopped_early_reason}", file=sys.stderr)
                break

        if REQUEST_DELAY_SECONDS > 0:
            time.sleep(REQUEST_DELAY_SECONDS)

    summary = {
        "processed": succeeded + failed,
        "succeeded": succeeded,
        "failed": failed,
        "skipped_reason": "",
        "stopped_early_reason": stopped_early_reason,
    }
    if job:
        job.note(f"processed={summary['processed']} succeeded={succeeded} failed={failed}")
        if stopped_early_reason:
            job.note(f"stopped_early: {stopped_early_reason}")
    return summary
