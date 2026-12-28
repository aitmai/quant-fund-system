"""
Factor report card entrypoint: which Stage 2 factors predict anything?
Read-only: writes nothing to the database or to disk.

Usage:
    python scripts/run_factor_report.py                  # public prices, no database needed
    python scripts/run_factor_report.py --from-db        # all four stored factors
    python scripts/run_factor_report.py --ignore-join-dates   # shows the hindsight bias

Public mode covers the price-based factors only; quality and value need
the filings stored in the database. Method: docs/factor_report_card.md.
"""

import argparse
import sys
from datetime import date

sys.path.insert(0, ".")

# Must run BEFORE any `src.*` import below — see run_ingestion_cron.py
# for why placement matters (module-level env reads in provider files).
from dotenv import load_dotenv
load_dotenv()

import pandas as pd

from src.scoring import factor_report

# DESIGN.md §8.7 reserves the most recent 1-2 years as a run-once holdout.
# Choosing factors from this report is tuning, so it stops short of them.
HOLDOUT_YEARS = 2
MIN_PRICE_COVERAGE = 0.95


def load_public_data(start: date, end: date):
    """S&P 500 members from Wikipedia, adjusted closes from Yahoo."""
    import yfinance as yf
    from src.universe.index_sources import fetch_sp500_constituents

    members = pd.DataFrame(fetch_sp500_constituents())
    if members.empty:
        raise RuntimeError("could not load the S&P 500 list from Wikipedia")
    members = members.drop_duplicates("ticker").set_index("ticker")

    def download(tickers):
        # yfinance's `end` is exclusive.
        frame = yf.download(tickers, start=start, end=end + pd.Timedelta(days=1), auto_adjust=True, progress=False)
        return frame["Close"].dropna(axis=1, how="all")

    prices = download(list(members.index))
    missing = members.index.difference(prices.columns)
    if len(missing):  # Yahoo drops a few tickers from large batches; ask once more
        prices = pd.concat([prices, download(list(missing))], axis=1)
    missing = members.index.difference(prices.columns)

    # A company listed after `end` has no prices to find; that is not a failure.
    joined = pd.to_datetime(members["date_added"], errors="coerce")
    failed = [t for t in missing if not joined[t] > pd.Timestamp(end)]
    print(f"Prices: {prices.shape[1]}/{len(members)} tickers; no data for {len(missing)}: {', '.join(missing) or 'none'}")
    print(f"Join date unknown (excluded): {joined.isna().sum()}")
    if len(failed) > (1 - MIN_PRICE_COVERAGE) * len(members):
        raise RuntimeError(f"{len(failed)} tickers have no prices; Yahoo is probably throttling, try again later")

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    return prices.sort_index(), members["sector"].fillna("Unknown").to_dict(), joined


def load_db_data(conn, start: date, end: date):
    """Stored factor scores (last date of each month, latest run) and prices."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (fs.ticker, fs.score_date)
                   fs.score_date, fs.ticker, fs.momentum_z, fs.quality_z, fs.value_z, fs.lowvol_z
            FROM factor_scores fs
            LEFT JOIN job_runs jr ON jr.run_id = fs.run_id
            WHERE fs.score_date IN (
                SELECT MAX(score_date) FROM factor_scores
                WHERE score_date BETWEEN %s AND %s
                GROUP BY date_trunc('month', score_date)
            )
            ORDER BY fs.ticker, fs.score_date, jr.start_time DESC NULLS LAST, fs.run_id DESC
            """,
            (start, end),
        )
        scores = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
        cur.execute(
            "SELECT date, ticker, COALESCE(adj_close, close) AS price FROM price_history WHERE date BETWEEN %s AND %s",
            (start, end),
        )
        prices = pd.DataFrame(cur.fetchall(), columns=["date", "ticker", "price"])
    if scores.empty or prices.empty:
        raise RuntimeError(f"no factor_scores or price_history rows between {start} and {end}; try a later --end-date")

    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.astype({"price": float}).pivot(index="date", columns="ticker", values="price").sort_index()

    # A score dated on a weekend or holiday was built from the prior close.
    position = prices.index.searchsorted(pd.to_datetime(scores["score_date"]), side="right") - 1
    scores = scores[position >= 0].assign(score_date=prices.index[position[position >= 0]])
    return scores.set_index(["score_date", "ticker"]).astype(float), prices


def main() -> int:
    default_end = (pd.Timestamp.today() - pd.DateOffset(years=HOLDOUT_YEARS)).date()
    parser = argparse.ArgumentParser(description="Report how well each Stage 2 factor predicts, on its own.")
    parser.add_argument("--from-db", action="store_true", help="Use stored factor_scores and price_history instead of public prices")
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2005, 1, 1), help="First price date (default: 2005-01-01)")
    parser.add_argument("--end-date", type=date.fromisoformat, default=default_end,
                        help=f"Last price date (default: {HOLDOUT_YEARS} years ago, keeping the DESIGN.md 8.7 holdout unseen)")
    parser.add_argument("--ignore-join-dates", action="store_true",
                        help="Public mode only: score today's members even before they joined the index. Biased; shows by how much.")
    args = parser.parse_args()

    try:
        if args.from_db:
            from src.db import get_connection
            conn = get_connection()
            try:
                signals, prices = load_db_data(conn, args.start_date, args.end_date)
            finally:
                conn.close()
        else:
            prices, sector_map, joined = load_public_data(args.start_date, args.end_date)
            signals = factor_report.price_signals(prices, sector_map, None if args.ignore_join_dates else joined)
        if signals.empty:
            raise RuntimeError("no signals could be computed for this date range")
        report = factor_report.build_report(signals, prices)
    except Exception as exc:
        print(f"ERROR: factor report failed: {exc}", file=sys.stderr)
        return 1

    dates = signals.index.get_level_values("score_date")
    per_month = signals.groupby(level="score_date").size()
    print(f"Scored {dates.nunique()} months, {dates.min().date()} to {dates.max().date()}, "
          f"{per_month.min()}-{per_month.max()} stocks a month")
    if args.end_date > default_end:
        print("WARNING: this range includes the DESIGN.md 8.7 holdout. Do not choose factors from it.")

    for target, rows in report.groupby("target"):
        print(f"\n=== Predicting {target} ===")
        print(rows.drop(columns="target").dropna(axis=1, how="all").round(3).to_string(index=False))

    if {"lowvol_252d", "lowvol_60d"} <= set(signals.columns):
        print("\n=== 252-day minus 60-day volatility window, same stocks ===")
        print(factor_report.compare_signals(signals, prices, "lowvol_252d", "lowvol_60d").round(3).to_string(index=False))
    print("\nCaution: history scored from today's index members leaves out companies that failed or were dropped, "
          "so read the return results with care.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
