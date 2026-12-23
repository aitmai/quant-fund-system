"""
Price ingestion — backfill then maintenance (DESIGN.md §5).

Single code path for both phases, per the design: whether a ticker is in
"backfill" or "maintenance" mode falls out of its ingestion_state row,
not a separate branch of code.
  - Never attempted (last_fetched_date IS NULL)      -> full backfill fetch
  - pending/failed with retry_count < 3               -> retry (backfill or a
                                                         previously-failed maintenance fetch)
  - complete but missing the latest session           -> incremental maintenance fetch
Newly added tickers (from universe sync) automatically re-enter backfill,
since they get a fresh ingestion_state row with no last_fetched_date.

Only completed sessions are stored, and last_fetched_date is the newest bar
actually stored, never the date the job ran. This cron runs around the
clock: recording "today" before today's close existed made the next fetch
start from tomorrow, so that session was skipped for good.

A maintenance fetch re-requests the newest stored bar along with the new
ones. The ticker's whole history is downloaded instead when stored sessions
are missing, or when that bar's adj_close no longer matches: a split or
dividend has restated it, so every older bar is on the wrong basis too.
"""

import os
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, NamedTuple, Optional, Tuple

from psycopg2.extras import execute_values

from . import budget
from ..market_calendar import GAP_ALLOWANCE, last_completed_session, trading_days
from ..providers.price_provider_base import AllProvidersUnavailableError, PriceBar, PriceProviderError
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
# How long to leave a ticker alone after a fetch that brought no new bar
# (provider running late, trading halt), instead of asking again every hour.
RECHECK_HOURS = 6
# Relative adj_close change that counts as a restatement. Above the
# cent-level rounding differences between Tiingo and Yahoo, below an
# ordinary quarterly dividend.
RESTATEMENT_TOLERANCE = 0.001


@dataclass(frozen=True)
class StoredHistory:
    """The usable bars price_history holds for one ticker."""
    first_date: date
    last_date: date
    last_adj_close: Optional[float]
    bar_count: int

    @property
    def has_gaps(self) -> bool:
        expected = len(trading_days(self.first_date, self.last_date))
        return expected - self.bar_count > GAP_ALLOWANCE


class PriceUpdate(NamedTuple):
    bars: List[PriceBar]
    provider: str
    api_calls: int = 1
    reload_reason: Optional[str] = None  # set when the whole history was downloaded again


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


def get_candidates(conn, limit: int, last_session: Optional[date] = None):
    last_session = last_session or last_completed_session()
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
                     OR (s.fetch_status = 'complete' AND s.last_fetched_date < %s
                         AND s.last_attempt_at < NOW() - INTERVAL '%s hours')
                     OR (s.fetch_status = 'failed' AND s.last_attempt_at < NOW() - INTERVAL '%s days')
                  )
                ORDER BY s.priority_rank ASC, s.last_attempt_at ASC NULLS FIRST
                LIMIT %s
                """,
                (MAX_RETRY_COUNT, last_session, RECHECK_HOURS, FAILED_RETRY_COOLDOWN_DAYS, limit),
            )
            return cur.fetchall()


def fetch_stored_history(conn, tickers: List[str]) -> Dict[str, StoredHistory]:
    """One query for every ticker about to be fetched. Tickers with no
    stored prices are absent from the result. Rows without a close don't
    count: earlier versions stored Yahoo's empty closes as NULL."""
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, MIN(date), MAX(date),
                       (ARRAY_AGG(adj_close ORDER BY date DESC))[1], COUNT(*)
                FROM price_history
                WHERE ticker = ANY(%s) AND close IS NOT NULL
                GROUP BY ticker
                """,
                (tickers,),
            )
            rows = cur.fetchall()
    return {
        ticker: StoredHistory(first, last, float(adj_close) if adj_close is not None else None, count)
        for ticker, first, last, adj_close, count in rows
    }


def fetch_price_update(conn, ticker: str, stored: Optional[StoredHistory], last_session: date) -> PriceUpdate:
    """Fetch whatever `ticker` needs to be complete through last_session."""
    backfill_start = last_session - timedelta(days=365 * DEFAULT_BACKFILL_YEARS)
    if stored is None:
        return PriceUpdate(*_fetch_completed_bars(conn, ticker, backfill_start, last_session))

    # From the first stored bar, so no older row is left on a previous basis.
    reload_start = min(stored.first_date, backfill_start)
    if stored.has_gaps or stored.last_date > last_session:
        bars, provider = _fetch_completed_bars(conn, ticker, reload_start, last_session)
        return PriceUpdate(bars, provider, reload_reason="missing or unfinished sessions")

    bars, provider = _fetch_completed_bars(conn, ticker, stored.last_date, last_session)
    if _is_restated(stored, bars):
        bars, provider = _fetch_completed_bars(conn, ticker, reload_start, last_session)
        return PriceUpdate(bars, provider, api_calls=2, reload_reason="restated prices")
    return PriceUpdate(bars, provider)


def _fetch_completed_bars(conn, ticker: str, start: date, last_session: date) -> Tuple[List[PriceBar], str]:
    """Bars for completed sessions only, one per date, oldest first."""
    bars, provider = fetch_with_fallback(conn, ticker, start, last_session)
    # Yahoo can append a live bar for a session that is still trading, repeat
    # a date, or return the newest session with an empty close.
    by_date = {bar.date: bar for bar in bars if bar.date <= last_session and bar.close is not None}
    if not by_date:
        raise PriceProviderError(f"{provider} returned no completed sessions for {ticker} since {start}")
    return [by_date[day] for day in sorted(by_date)], provider


def _is_restated(stored: StoredHistory, bars: List[PriceBar]) -> bool:
    refetched = next((bar.adj_close for bar in bars if bar.date == stored.last_date), None)
    if not refetched or not stored.last_adj_close:
        return True  # can't be compared, and a missed split corrupts everything before it
    return abs(refetched / stored.last_adj_close - 1) > RESTATEMENT_TOLERANCE


def upsert_price_bars(conn, bars):
    if not bars:
        return
    with conn:
        with conn.cursor() as cur:
            execute_values(
                cur,
                """
                INSERT INTO price_history (ticker, date, open, high, low, close, volume, adj_close)
                VALUES %s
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
            "reloaded": 0,
            "skipped_reason": reason,
            "stopped_early_reason": "",
        }

    last_session = last_completed_session()
    candidates = get_candidates(conn, tickers_remaining, last_session)
    stored_history = fetch_stored_history(conn, [ticker for ticker, _, _ in candidates])
    succeeded = 0
    reloaded = 0
    failed = 0
    consecutive_failures = 0
    stopped_early_reason = ""

    for ticker, _, retry_count in candidates:
        try:
            update = fetch_price_update(conn, ticker, stored_history.get(ticker), last_session)
            upsert_price_bars(conn, update.bars)
            mark_success(conn, ticker, update.bars[-1].date, update.provider)
            budget.record_usage(conn, "price", calls=update.api_calls)
            if update.reload_reason:
                print(f"INFO: {ticker}: {update.reload_reason}, reloaded {len(update.bars)} bars")
                reloaded += 1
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
        "reloaded": reloaded,
        "skipped_reason": "",
        "stopped_early_reason": stopped_early_reason,
    }
    if job:
        job.note(
            f"processed={summary['processed']} succeeded={succeeded} failed={failed} reloaded={reloaded}"
        )
        if stopped_early_reason:
            job.note(f"stopped_early: {stopped_early_reason}")
    return summary
