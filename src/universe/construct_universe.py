"""
Universe construction (DESIGN.md §3 Stage 1, §6.1).

Two entry points, both writing to the SAME universe/universe_changes
tables (tagged by source), per the manual+cron coexistence rule in
DESIGN.md §4:
  - sync_index_universe(): diffs current index constituents against
    what's already in `universe`, adding/deactivating as needed.
  - upload_manual_tickers(): adds a manually-curated ticker list.

Liquidity filtering (market cap floor, avg dollar volume floor) is kept
as a SEPARATE function (apply_liquidity_filters) rather than folded into
the sync, because avg_dollar_volume can't be computed for a brand-new
ticker until price_history has backfilled — see its docstring.

Known gap (flagging rather than silently guessing): `market_cap` has no
free bulk source at this stage — FMP's per-ticker /stable/profile endpoint
would give it, but that's a 4th API call per ticker competing with the
fundamentals budget, AND (learned 2026-07-13, after /stable/sp500-constituent
turned out to require a paid plan) it may itself be paid-gated on the free
tier — untested. Left NULL for now; market_cap enrichment is a good
candidate for a future lightweight pass, not wired into the daily budget
math yet.
"""

import re
import sys
from datetime import date
from typing import Dict, Iterable, List, Optional, Set, Tuple

from . import index_sources

# A sync that wants to remove more than this share of the active index
# tickers is treated as a bad download, not as real index turnover. The
# scheduled runs of Oct-Dec 2026 removed 3, 0 and 1 of 503 tickers; 5%
# (25 of 503) sits well above that and well below a half-loaded page. It is
# a judgment call, not an estimated parameter.
MAX_REMOVAL_FRACTION = 0.05
# Floor, so a small universe can still lose a few names in one sync.
MIN_REMOVAL_LIMIT = 5


class UniverseSyncAborted(RuntimeError):
    """The fetched constituent list can't be trusted, so nothing was
    written. An out-of-date universe is recoverable; an emptied one stops
    ingestion and scoring, and leaves false removals in universe_changes,
    which DESIGN.md §8.2 relies on for point-in-time membership."""


def parse_bare_ticker_list(text: str) -> List[str]:
    """Extracts tickers from raw text that may use one-per-line,
    comma-separated, or a mix of both — splits on any comma or
    whitespace run, uppercases, dedupes while preserving first-seen
    order, and drops empty tokens. Shared by scripts/lookup_ticker_sectors.py
    and the GUI's bulk-upload route (src/gui/routes.py) so both accept
    the exact same input formats rather than each parsing it slightly
    differently."""
    raw_tokens = re.split(r"[,\s]+", text.strip())
    seen: Set[str] = set()
    tickers: List[str] = []
    for token in raw_tokens:
        ticker = token.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            tickers.append(ticker)
    return tickers


def _fetch_selected_sources(include_sp500: bool, include_russell1000: bool) -> Tuple[Dict[str, dict], bool]:
    """Returns ({ticker: {company_name, sector, source_index}}, complete),
    deduped (Russell 1000 constituent info wins on overlap since it's the
    broader index and this repo treats S&P 500 as informational tagging
    only). `complete` is False if Russell 1000 was requested but came back
    empty, meaning the list can't be used to decide what to remove.

    The fetchers return [] on failure rather than raising, so an empty list
    here always means "no data", never "the index has no members"."""
    combined: Dict[str, dict] = {}
    complete = True

    if include_sp500:
        sp500_rows = index_sources.fetch_sp500_constituents()
        if not sp500_rows:
            raise UniverseSyncAborted("S&P 500 constituent list came back empty; universe left unchanged.")
        for row in sp500_rows:
            combined[row["ticker"]] = {**row, "source_index": "sp500"}

    if include_russell1000:
        russell_rows = index_sources.fetch_russell1000_constituents()
        # Best-effort source (see index_sources.py), so this alone doesn't
        # fail the sync.
        complete = bool(russell_rows)
        for row in russell_rows:
            combined[row["ticker"]] = {**row, "source_index": "russell1000"}

    if not combined:
        raise UniverseSyncAborted("No constituents fetched from any source; universe left unchanged.")

    return combined, complete


def _check_removal_count(removing: int, active: int) -> None:
    limit = max(MIN_REMOVAL_LIMIT, int(active * MAX_REMOVAL_FRACTION))
    if removing > limit:
        raise UniverseSyncAborted(
            f"Sync would deactivate {removing} of {active} active index tickers (limit {limit}); "
            f"universe left unchanged. Either the constituent list is incomplete, or this run left out "
            f"an index synced earlier (see --include-russell1000). If the change is genuine, rerun "
            f"scripts/run_universe_sync.py with --allow-large-removal."
        )


def sync_index_universe(
    conn,
    include_sp500: bool = True,
    include_russell1000: bool = False,
    run_type: str = "cron",
    triggered_by: Optional[str] = None,
    allow_large_removal: bool = False,
) -> dict:
    """Diff fetched index constituents against the current auto-sourced
    universe. Adds new tickers, deactivates ones that dropped out of the
    index. Never touches manually-added tickers (source='manual') even
    if they're absent from the index feeds.

    Raises UniverseSyncAborted, before writing anything, if the fetched
    list is empty or would remove an implausible share of the universe.
    `allow_large_removal` lifts the second check only."""
    fetched, complete = _fetch_selected_sources(include_sp500, include_russell1000)
    fetched_tickers: Set[str] = set(fetched.keys())

    with conn:
        with conn.cursor() as cur:
            cur.execute("SELECT ticker FROM universe WHERE source = 'auto' AND is_active = TRUE")
            current_auto_tickers: Set[str] = {row[0] for row in cur.fetchall()}

    to_add = fetched_tickers - current_auto_tickers
    to_remove = current_auto_tickers - fetched_tickers
    removals_skipped = 0
    if not complete:
        removals_skipped = len(to_remove)
        to_remove = set()
    elif not allow_large_removal:
        _check_removal_count(len(to_remove), len(current_auto_tickers))
    today = date.today()

    with conn:
        with conn.cursor() as cur:
            # Upsert EVERY fetched ticker, not just newly-added ones —
            # otherwise a ticker that already existed in `universe` before
            # sector-scraping was added to this function would never get
            # backfilled, since it's neither new (not in to_add) nor
            # removed (not in to_remove): the old loop silently skipped
            # it forever. ON CONFLICT's COALESCE(EXCLUDED.x, universe.x)
            # only fills in what's currently NULL, so re-running this
            # against tickers that already have correct data is a no-op —
            # safe to do unconditionally on every sync.
            for ticker, info in fetched.items():
                cur.execute(
                    """
                    INSERT INTO universe (ticker, company_name, sector, exchange, is_active, source, added_date, cik)
                    VALUES (%s, %s, %s, NULL, TRUE, 'auto', %s, %s)
                    ON CONFLICT (ticker) DO UPDATE SET
                        is_active = TRUE, source = 'auto',
                        company_name = COALESCE(EXCLUDED.company_name, universe.company_name),
                        sector = COALESCE(EXCLUDED.sector, universe.sector),
                        cik = COALESCE(EXCLUDED.cik, universe.cik)
                    """,
                    (ticker, info.get("company_name"), info.get("sector"), today, info.get("cik")),
                )

            for ticker in to_add:
                info = fetched[ticker]
                cur.execute(
                    """
                    INSERT INTO universe_changes (ticker, change_type, change_date, source_index, detected_by, reason)
                    VALUES (%s, 'added', %s, %s, %s, %s)
                    """,
                    (ticker, today, info.get("source_index"), run_type, "index constituent sync"),
                )

            for ticker in to_remove:
                cur.execute(
                    "UPDATE universe SET is_active = FALSE WHERE ticker = %s AND source = 'auto'",
                    (ticker,),
                )
                cur.execute(
                    """
                    INSERT INTO universe_changes (ticker, change_type, change_date, source_index, detected_by, reason)
                    VALUES (%s, 'removed', %s, NULL, %s, %s)
                    """,
                    (ticker, today, run_type, "dropped from index constituent list"),
                )

            # Backfill cik for tickers that already existed before this
            # column existed (e.g. universe rows synced before the FMP ->
            # SEC EDGAR fundamentals switch). Only fills where currently
            # NULL — never overwrites a value that's already there.
            already_present = fetched_tickers & current_auto_tickers
            for ticker in already_present:
                cik = fetched[ticker].get("cik")
                if cik:
                    cur.execute(
                        "UPDATE universe SET cik = %s WHERE ticker = %s AND cik IS NULL",
                        (cik, ticker),
                    )

    return {
        "added": len(to_add),
        "removed": len(to_remove),
        "removals_skipped": removals_skipped,
        "total_fetched": len(fetched_tickers),
    }


def upload_manual_tickers(
    conn, tickers: Iterable[Dict], run_type: str = "manual", triggered_by: Optional[str] = None
) -> dict:
    """`tickers` is an iterable of dicts with at least {"ticker": ...},
    optionally {"company_name": ..., "sector": ..., "exchange": ...}.
    Manually-added tickers are never auto-deactivated by sync_index_universe."""
    today = date.today()
    added = 0
    with conn:
        with conn.cursor() as cur:
            for row in tickers:
                ticker = row["ticker"].strip().upper()
                if not ticker:
                    continue
                cur.execute(
                    """
                    INSERT INTO universe (ticker, company_name, sector, exchange, is_active, source, added_date)
                    VALUES (%s, %s, %s, %s, TRUE, 'manual', %s)
                    ON CONFLICT (ticker) DO UPDATE SET
                        is_active = TRUE,
                        company_name = COALESCE(EXCLUDED.company_name, universe.company_name),
                        sector = COALESCE(EXCLUDED.sector, universe.sector),
                        exchange = COALESCE(EXCLUDED.exchange, universe.exchange)
                    """,
                    (ticker, row.get("company_name"), row.get("sector"), row.get("exchange"), today),
                )
                cur.execute(
                    """
                    INSERT INTO universe_changes (ticker, change_type, change_date, source_index, detected_by, reason)
                    VALUES (%s, 'added', %s, NULL, %s, %s)
                    """,
                    (ticker, today, run_type, "manual ticker upload"),
                )
                added += 1
    return {"added": added}


def apply_liquidity_filters(
    conn, min_avg_dollar_volume: float = 1_000_000, lookback_days: int = 60
) -> dict:
    """Deactivates any active ticker whose trailing-`lookback_days` average
    dollar volume (close * volume) is below `min_avg_dollar_volume`.

    Only evaluates tickers that already have at least `lookback_days` of
    price_history — a ticker mid-backfill is left alone rather than
    prematurely deactivated for "insufficient data," which would just
    mean re-adding it once its backfill catches up. Run this periodically
    (e.g. as part of the monthly universe sync) once backfill has had
    time to populate price_history.
    """
    today = date.today()
    with conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticker, AVG(close * volume) AS avg_dollar_vol, COUNT(*) AS n
                FROM price_history
                WHERE date >= CURRENT_DATE - INTERVAL '%s days'
                GROUP BY ticker
                HAVING COUNT(*) >= %s
                """,
                (lookback_days, lookback_days // 2),  # tolerate some missing trading days
            )
            volumes = {row[0]: float(row[1]) for row in cur.fetchall() if row[1] is not None}

    deactivated = []
    with conn:
        with conn.cursor() as cur:
            for ticker, avg_dollar_vol in volumes.items():
                cur.execute(
                    "UPDATE universe SET avg_dollar_volume = %s WHERE ticker = %s",
                    (avg_dollar_vol, ticker),
                )
                if avg_dollar_vol < min_avg_dollar_volume:
                    cur.execute(
                        "UPDATE universe SET is_active = FALSE WHERE ticker = %s AND is_active = TRUE",
                        (ticker,),
                    )
                    cur.execute(
                        """
                        INSERT INTO universe_changes (ticker, change_type, change_date, source_index, detected_by, reason)
                        VALUES (%s, 'removed', %s, NULL, 'cron', %s)
                        """,
                        (ticker, today, f"avg dollar volume ${avg_dollar_vol:,.0f} below floor ${min_avg_dollar_volume:,.0f}"),
                    )
                    deactivated.append(ticker)

    return {"evaluated": len(volumes), "deactivated": len(deactivated), "deactivated_tickers": deactivated}
