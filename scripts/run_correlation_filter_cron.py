"""
Daily Stage 4 — Correlation + Sector-Cap Filter — DESIGN.md §3 Stage 4,
§13 Phase 4.

Takes Stage 3's ranked shortlist and drops any candidate that's either
too correlated with something already accepted (a candidate ranked
higher this run, OR an existing held long-sleeve position) or would
break one of two sector limits:

  - Today's list: at most MAX_NAMES_PER_SECTOR accepted names per GICS
    sector per run, so one sector can't dominate a day's picks. Existing
    holdings don't count here. They used to, which capped the whole fund
    at 3 names x 11 sectors = 33 stocks: once those were bought, every
    later run rejected everything.
  - The whole book: holdings plus today's accepted names in one sector
    may not exceed SECTOR_CAP_PCT of total NAV, in dollars. This is the
    cap DESIGN.md specifies.

Processes candidates in P(outperform) rank order, greedily: the
best-ranked candidate is checked first, and once accepted becomes part
of what subsequent, lower-ranked candidates are checked against — so a
later near-duplicate of an already-accepted name gets excluded, not the
other way around.

KNOWN v1 LIMITATIONS (explicit open items, same pattern as this repo's
other phase addenda):
  - The dollar cap uses a flat rough size per candidate
    (CANDIDATE_DOLLARS), because Stage 5 computes the real size later.
    Real sizes differ by a few hundred dollars, against a cap of about
    $150,000 at a $1M NAV. One day's list can never reach that cap on
    its own (50 x $1,000 is 5% of NAV), which is why holdings count
    towards it and why the per-day name limit is still needed. While the
    book is small, the name limit does the work.
  - A stock already held is never bought again ("already_held"). It was
    excluded before too, but only because its correlation with itself is
    1.00. Held names still take up places in the Stage 3 shortlist, so
    buying slows as the book grows. Adding to existing positions, or
    ranking only names not yet held, are both strategy decisions that
    DESIGN.md doesn't make, so neither is made here.
  - A ticker with no sector in `universe` skips both sector limits.
  - A candidate with fewer than MIN_CORRELATION_HISTORY_DAYS of
    price_history is let through with correlation_flag=False rather
    than excluded — logged via job.note(), not silently skipped. A
    newly-listed or thinly-traded ticker shouldn't be penalized for
    something Stage 1/2 already let through; the sector limits still
    apply to it regardless.
  - "Currently held" for the correlation check means long-sleeve
    positions only (per DESIGN.md's own Stage 4 input: "Stage 3
    shortlist plus all currently held positions") — hedge-sleeve
    instruments (VIX futures, SPY puts) aren't equities and don't
    belong in an equity return-correlation matrix.

Usage:
    python scripts/run_correlation_filter_cron.py
    python scripts/run_correlation_filter_cron.py --score-date 2026-07-15
"""

import argparse
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

import pandas as pd

from src.db import get_connection
from src.filtering.shortlist_filter import filter_shortlist
from src.job_run import JobRun

STAGE3_SHORTLIST_SIZE = int(os.environ.get("STAGE3_SHORTLIST_SIZE", "50"))
CORRELATION_WINDOW_DAYS = int(os.environ.get("CORRELATION_WINDOW_DAYS", "60"))
CORRELATION_EXCLUSION_THRESHOLD = float(os.environ.get("CORRELATION_EXCLUSION_THRESHOLD", "0.85"))
SECTOR_CAP_PCT = float(os.environ.get("SECTOR_CAP_PCT", "0.15"))
TARGET_SHORTLIST_SIZE = int(os.environ.get("TARGET_SHORTLIST_SIZE", "20"))  # DESIGN.md's stated Stage 4 output target (~10-20 names)
MAX_NAMES_PER_SECTOR = max(1, round(TARGET_SHORTLIST_SIZE * SECTOR_CAP_PCT))  # per day's list, not per book
CANDIDATE_DOLLARS = float(os.environ.get("RISK_SIZING_BASE_DOLLAR_AMOUNT", "1000"))  # same variable Stage 5 sizes from
MIN_CORRELATION_HISTORY_DAYS = 30  # below this, correlation isn't computed, sector limits still apply


def _fetch_stage3_shortlist(cur, score_date, limit):
    # Scoped to the SINGLE most recent completed ml_ranking run for this
    # score_date — NOT merged across every historical rerun. Discovered
    # via a live run (2026-07-15): ml_rankings/correlation_filtered_shortlist
    # have no run-level dedup, so re-running Stage 3 or Stage 4 multiple
    # times on the same day (as happens routinely while debugging, or
    # after a retry) accumulates a NEW set of rows per run rather than
    # replacing the previous run's rows. The old DISTINCT ON query below
    # merged every historical run's rows together — harmless for Stage 3
    # itself (a deterministic model scores the same ticker identically
    # across reruns, so DISTINCT ON's "best score" pick was a no-op in
    # practice), but the same pattern in Stage 5's read of THIS stage's
    # output was actively wrong (see run_risk_sizing_cron.py's fix).
    # Scoping here too for consistency, even though it wasn't visibly
    # broken — a future non-deterministic model change would silently
    # reintroduce the same class of bug otherwise.
    cur.execute(
        """
        WITH latest_run AS (
            SELECT r.run_id
            FROM ml_rankings r
            JOIN job_runs j ON j.run_id = r.run_id
            WHERE r.score_date = %s
            ORDER BY j.start_time DESC
            LIMIT 1
        )
        SELECT ticker, p_outperform
        FROM ml_rankings
        WHERE score_date = %s AND run_id = (SELECT run_id FROM latest_run)
        ORDER BY p_outperform DESC
        """,
        (score_date, score_date),
    )
    rows = cur.fetchall()
    return rows[:limit]


def _fetch_held_long_positions(cur):
    cur.execute("SELECT ticker, market_value FROM positions WHERE sleeve = 'long'")
    return cur.fetchall()


def _fetch_total_nav(cur, as_of_date):
    """Latest snapshot NAV on or before as_of_date, or the initial capital
    if there is no snapshot yet. None if the fund isn't set up."""
    cur.execute(
        "SELECT total_nav FROM portfolio_snapshots WHERE snapshot_date <= %s ORDER BY snapshot_date DESC LIMIT 1",
        (as_of_date,),
    )
    row = cur.fetchone()
    if row is None:
        cur.execute("SELECT initial_capital FROM fund_metadata WHERE id = 1")
        row = cur.fetchone()
    return float(row[0]) if row else None


def _fetch_sectors(cur, tickers):
    if not tickers:
        return {}
    cur.execute("SELECT ticker, sector FROM universe WHERE ticker = ANY(%s)", (list(tickers),))
    return dict(cur.fetchall())


def _fetch_returns_matrix(cur, tickers, as_of_date, window_days):
    """Wide DataFrame: index=date, columns=ticker, values=daily pct return,
    over the trailing window_days trading days ending on/before as_of_date.
    Tickers with too little history end up as all-NaN columns — callers
    check coverage before trusting a given ticker's correlations."""
    if not tickers:
        return pd.DataFrame()
    lookback_start = as_of_date - timedelta(days=int(window_days * 1.6))  # generous calendar-day buffer for weekends/holidays
    cur.execute(
        """
        SELECT ticker, date, close FROM price_history
        WHERE ticker = ANY(%s) AND date <= %s AND date >= %s
        ORDER BY date
        """,
        (list(tickers), as_of_date, lookback_start),
    )
    rows = cur.fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ticker", "date", "close"])
    df["close"] = df["close"].astype(float)
    wide = df.pivot(index="date", columns="ticker", values="close").sort_index()
    wide = wide.tail(window_days + 1)  # +1 so pct_change() yields window_days return observations
    return wide.pct_change(fill_method=None).dropna(how="all")


def main():
    parser = argparse.ArgumentParser(description="Stage 4 correlation + sector-cap filter (Phase 4).")
    parser.add_argument("--score-date", help="Filter as of this date, YYYY-MM-DD. Defaults to today.")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()
    score_date = date.fromisoformat(args.score_date) if args.score_date else date.today()

    conn = get_connection()
    try:
        with JobRun(conn, stage="correlation_filter", run_type="cron", triggered_by=args.triggered_by) as job:
            with conn.cursor() as cur:
                candidates = _fetch_stage3_shortlist(cur, score_date, STAGE3_SHORTLIST_SIZE)
                if not candidates:
                    print(f"ERROR: no ml_rankings rows found for {score_date}. Run Stage 3 first.", file=sys.stderr)
                    sys.exit(1)

                held_values = {t: float(value) for t, value in _fetch_held_long_positions(cur)}
                total_nav = _fetch_total_nav(cur, score_date)
                if total_nav is None:
                    if held_values:
                        print("ERROR: positions exist but no NAV was found, so the sector cap can't be applied. "
                              "Run scripts/init_fund_metadata.py first.", file=sys.stderr)
                        sys.exit(1)
                    job.note("no NAV yet, dollar sector cap not applied")

                candidate_tickers = [t for t, _ in candidates]
                all_tickers = list(set(candidate_tickers) | set(held_values))

                sectors = _fetch_sectors(cur, all_tickers)
                returns = _fetch_returns_matrix(cur, all_tickers, score_date, CORRELATION_WINDOW_DAYS)

            decisions = filter_shortlist(
                candidates, held_values, sectors, returns,
                max_names_per_sector=MAX_NAMES_PER_SECTOR,
                max_sector_dollars=None if total_nav is None else total_nav * SECTOR_CAP_PCT,
                candidate_dollars=CANDIDATE_DOLLARS,
                correlation_threshold=CORRELATION_EXCLUSION_THRESHOLD,
                min_history_days=MIN_CORRELATION_HISTORY_DAYS,
            )
            for d in decisions:
                if not d.has_history and d.ticker not in held_values:
                    job.note(f"{d.ticker}: insufficient price history for correlation check, sector limits still applied")
            accepted = [d for d in decisions if d.final_rank is not None]
            excluded = [d for d in decisions if d.final_rank is None]

            with conn:
                with conn.cursor() as cur:
                    # Delete existing rows for this score_date before
                    # inserting fresh ones, atomically — same fix as
                    # run_ml_ranking_cron.py's insert loop; see that
                    # script's comment for the full story.
                    cur.execute("DELETE FROM correlation_filtered_shortlist WHERE score_date = %s", (score_date,))
                    for d in decisions:
                        cur.execute(
                            """
                            INSERT INTO correlation_filtered_shortlist
                                (ticker, score_date, correlation_flag, sector_cap_flag, excluded_due_to,
                                 final_rank, run_type, run_id)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (ticker, score_date, run_id) DO UPDATE
                                SET correlation_flag = EXCLUDED.correlation_flag,
                                    sector_cap_flag = EXCLUDED.sector_cap_flag,
                                    excluded_due_to = EXCLUDED.excluded_due_to,
                                    final_rank = EXCLUDED.final_rank
                            """,
                            (d.ticker, score_date, d.correlation_flag, d.sector_cap_flag, d.excluded_due_to,
                             d.final_rank, "cron", job.run_id),
                        )

            job.note(f"{len(accepted)}/{len(candidates)} candidates passed the filter")
            print(f"Filtered {len(candidates)} Stage 3 candidates -> {len(accepted)} passed")
            print("Accepted, in rank order:")
            for d in accepted:
                print(f"  {d.final_rank:2d}. {d.ticker}")
            if excluded:
                print("Excluded:")
                for d in excluded:
                    print(f"  {d.ticker:6s}  {d.excluded_due_to}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
