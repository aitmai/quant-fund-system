"""
Price ingestion — backfill then maintenance (DESIGN.md §5).

Single code path for both phases, per the design: whether a ticker is in
"backfill" or "maintenance" mode falls out of its ingestion_state row,
not a separate branch of code.
  - Never attempted (last_fetched_date IS NULL)      -> full backfill fetch
  - pending/failed with retry_count < 3               -> retry (backfill or a
                                                         previously-failed maintenance fetch)
  - complete but stale (last_fetched_date < today-1)  -> incremental maintenance fetch
Newly added tickers (from universe sync) automatically re-enter backfill,
since they get a fresh ingestion_state row with no last_fetched_date.
"""

import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from . import budget
from ..providers.price_provider_base import AllProvidersUnavailableError, PriceProviderError, PricesNotReadyError
from ..providers.provider_factory import fetch_with_fallback

DEFAULT_BACKFILL_YEARS = int(os.environ.get("PRICE_BACKFILL_YEARS", "3"))
MAX_RETRY_COUNT = 3
# Each fetch starts this many days early, only to look for splits. A split is
# reported on one day's row, and may be added after that day's price was
# fetched. Same API call, and older prices aren't rewritten.
SPLIT_LOOKBACK_DAYS = 10
# A provider that has had nothing new for this long isn't late: the ticker was
# probably delisted or renamed. Longer than any run of market holidays.
MAX_DAYS_WITHOUT_PRICES = 7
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


def get_candidates(conn, limit: int):
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.ticker, s.last_fetched_date, s.retry_count
                FROM ingestion_state s
                JOIN universe u ON u.ticker = s.ticker AND u.is_active = TRUE
                WHERE s.data_type = 'price'
                  AND (
                        (s.fetch_status IN ('pending', 'failed') AND s.retry_count < %s)
                     OR (s.fetch_status = 'complete' AND s.last_fetched_date < CURRENT_DATE - INTERVAL '1 day')
                     OR (s.fetch_status = 'failed' AND s.last_attempt_at < NOW() - INTERVAL '%s days')
                  )
                ORDER BY s.priority_rank ASC, s.last_attempt_at ASC NULLS FIRST
                LIMIT %s
                """,
                (MAX_RETRY_COUNT, FAILED_RETRY_COOLDOWN_DAYS, limit),
            )
            return cur.fetchall()


def upsert_price_bars(conn, bars):
    if not bars:
        return
    with conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO price_history (ticker, date, open, high, low, close, volume, adj_close, close_as_traded)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                ON CONFLICT (ticker, date) DO UPDATE SET
                    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                    close = EXCLUDED.close, volume = EXCLUDED.volume, adj_close = EXCLUDED.adj_close,
                    close_as_traded = TRUE
                """,
                [(b.ticker, b.date, b.open, b.high, b.low, b.close, b.volume, b.adj_close) for b in bars],
            )


def upsert_splits(conn, bars):
    """Stores the splits found in `bars`. The two providers could date the
    same split a day or two apart, and storing it twice would apply it
    twice, so a repeat of the same ratio within a week is ignored."""
    splits = [(b.ticker, b.date, b.split_ratio) for b in bars if b.split_ratio]
    if not splits:
        return
    with conn:
        with conn.cursor() as cur:
            for ticker, ex_date, ratio in splits:
                cur.execute(
                    """
                    INSERT INTO stock_splits (ticker, ex_date, ratio)
                    SELECT %(ticker)s, %(ex_date)s, %(ratio)s
                    WHERE NOT EXISTS (
                        SELECT 1 FROM stock_splits
                        WHERE ticker = %(ticker)s
                          AND ABS(ratio / %(ratio)s - 1) < 0.001
                          AND ABS(ex_date - %(ex_date)s) <= 7
                    )
                    ON CONFLICT (ticker, ex_date) DO UPDATE SET ratio = EXCLUDED.ratio
                    """,
                    {"ticker": ticker, "ex_date": ex_date, "ratio": ratio},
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


def mark_waiting(conn, ticker: str):
    """Sends the ticker to the back of the queue: not a success, so it is
    asked for again, and not a failure either."""
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ingestion_state
                SET fetch_status = 'pending', retry_count = 0, last_attempt_at = NOW()
                WHERE ticker = %s AND data_type = 'price'
                """,
                (ticker,),
            )


def last_closed_day(now: Optional[datetime] = None) -> date:
    """The last weekday whose trading session is over. During a session the
    providers return a live price, which must not be stored as that day's
    close. Holidays aren't known here, they just have no bar."""
    now = now or datetime.now(ZoneInfo("America/New_York"))
    day = now.date() if (now.hour, now.minute) >= (16, 15) else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def backfill_start(conn, ticker: str, today: date) -> date:
    """The default window, or the oldest stored row if that is older, so that
    downloading a ticker again never leaves some of its rows behind."""
    default = today - timedelta(days=365 * DEFAULT_BACKFILL_YEARS)
    with conn:
        with conn.cursor() as cur:
            cur.execute("SELECT MIN(date) FROM price_history WHERE ticker = %s", (ticker,))
            oldest = cur.fetchone()[0]
    return min(default, oldest) if oldest else default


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

    candidates = get_candidates(conn, tickers_remaining)
    today = date.today()
    last_closed = last_closed_day()
    succeeded = 0
    failed = 0
    waiting = 0
    consecutive_failures = 0
    stopped_early_reason = ""

    for ticker, last_fetched_date, retry_count in candidates:
        start_date = (
            last_fetched_date + timedelta(days=1)
            if last_fetched_date
            else backfill_start(conn, ticker, today)
        )
        if start_date > last_closed:
            # Already caught up (weekend, or before the close) — nothing to do.
            mark_success(conn, ticker, last_fetched_date, "n/a")
            consecutive_failures = 0
            continue

        try:
            bars, provider_used = fetch_with_fallback(
                conn, ticker, start_date - timedelta(days=SPLIT_LOOKBACK_DAYS), today
            )
            new_bars = [b for b in bars if start_date <= b.date <= last_closed and b.close is not None]
            if not new_bars:
                if (last_closed - start_date).days > MAX_DAYS_WITHOUT_PRICES:
                    raise PriceProviderError(f"{provider_used} has no prices for {ticker} since {start_date}")
                raise PricesNotReadyError(f"{provider_used} has no prices for {ticker} since {start_date} yet")
            upsert_splits(conn, bars)
            upsert_price_bars(conn, new_bars)
            # The newest day received, not today: today's bar may not exist
            # yet, and it would never be asked for again.
            mark_success(conn, ticker, max(b.date for b in new_bars), provider_used)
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
        except PricesNotReadyError as exc:
            print(f"INFO: {ticker} not updated: {exc}", file=sys.stderr)
            mark_waiting(conn, ticker)
            budget.record_usage(conn, "price", calls=1)
            waiting += 1
            consecutive_failures = 0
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
        "waiting": waiting,
        "skipped_reason": "",
        "stopped_early_reason": stopped_early_reason,
    }
    if job:
        job.note(f"processed={summary['processed']} succeeded={succeeded} failed={failed} waiting={waiting}")
        if stopped_early_reason:
            job.note(f"stopped_early: {stopped_early_reason}")
    return summary
