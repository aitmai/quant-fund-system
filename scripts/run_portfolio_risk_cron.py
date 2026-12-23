#!/usr/bin/env python3
"""
Stage 6 — portfolio-level risk aggregation (DESIGN.md §3), writes
portfolio_risk_snapshots.

Covers the long sleeve. The hedge sleeve isn't included: positions has no
strike or expiry for a put, so its market exposure can't be computed.

The optional throttle that feeds this back into Stage 5's sizing is not
part of this script.

Usage:
    python scripts/run_portfolio_risk_cron.py
    python scripts/run_portfolio_risk_cron.py --manual --triggered-by tony
"""

import argparse
import json
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, ".")

from dotenv import load_dotenv
load_dotenv()

import pandas as pd

from src.db import get_connection
from src.job_run import JobRun
from src.risk import portfolio_risk as risk

MARKET_TICKER = "SPY"
LOOKBACK_CALENDAR_DAYS = 365
MAX_DATA_AGE_DAYS = 7
MAX_SCORE_AGE_DAYS = 14
CLUSTER_THRESHOLD = float(os.environ.get("CORRELATION_EXCLUSION_THRESHOLD", "0.85"))  # same setting as Stage 4


def fetch_holdings(cur):
    cur.execute(
        """
        SELECT p.ticker, p.quantity, p.market_value, u.sector
        FROM positions p LEFT JOIN universe u ON u.ticker = p.ticker
        WHERE p.sleeve = 'long' AND p.quantity > 0
        ORDER BY p.ticker
        """
    )
    return cur.fetchall()


def fetch_prices(cur, tickers, today):
    """Two wide frames (raw close, adjusted close), index=date."""
    cur.execute(
        """
        SELECT ticker, date, close, COALESCE(adj_close, close) FROM price_history
        WHERE ticker = ANY(%s) AND date <= %s AND date >= %s AND close IS NOT NULL
        """,
        (tickers, today, today - timedelta(days=LOOKBACK_CALENDAR_DAYS)),
    )
    df = pd.DataFrame(cur.fetchall(), columns=["ticker", "date", "close", "adjusted"])
    df[["close", "adjusted"]] = df[["close", "adjusted"]].astype(float)
    wide = df.pivot(index="date", columns="ticker").sort_index()
    return wide["close"], wide["adjusted"]


def fetch_factor_scores(cur, tickers, today):
    cur.execute(
        """
        SELECT DISTINCT ON (f.ticker) f.ticker, f.momentum_z, f.quality_z, f.value_z, f.lowvol_z
        FROM factor_scores f JOIN job_runs j ON j.run_id = f.run_id
        WHERE f.ticker = ANY(%s) AND f.score_date <= %s AND f.score_date >= %s
        ORDER BY f.ticker, f.score_date DESC, j.start_time DESC
        """,
        (tickers, today, today - timedelta(days=MAX_SCORE_AGE_DAYS)),
    )
    names = ("Momentum", "Quality", "Value", "Low volatility")
    return {
        row[0]: {name: None if z is None else float(z) for name, z in zip(names, row[1:])}
        for row in cur.fetchall()
    }


def fetch_nav(cur, today):
    cur.execute(
        """
        SELECT total_nav FROM portfolio_snapshots
        WHERE snapshot_date <= %s AND snapshot_date >= %s AND total_nav > 0
        ORDER BY snapshot_date DESC LIMIT 1
        """,
        (today, today - timedelta(days=MAX_DATA_AGE_DAYS)),
    )
    row = cur.fetchone()
    return float(row[0]) if row else None


def value_holdings(holdings, closes, today):
    """({ticker: dollars}, [tickers valued at their last recorded value])."""
    oldest = today - timedelta(days=MAX_DATA_AGE_DAYS)
    values, stale = {}, []
    for ticker, quantity, recorded_value, _sector in holdings:
        series = closes[ticker].dropna() if ticker in closes else pd.Series(dtype=float)
        if not series.empty and series.index[-1] >= oldest:
            values[ticker] = float(quantity) * float(series.iloc[-1])
        else:
            values[ticker] = float(recorded_value or 0)
            stale.append(ticker)
    return values, stale


def run(conn, job, run_type, today=None):
    today = today or date.today()
    with conn.cursor() as cur:
        holdings = fetch_holdings(cur)
        if not holdings:
            job.note("no long positions, nothing to aggregate")
            return None
        tickers = [h[0] for h in holdings]
        closes, adjusted = fetch_prices(cur, tickers + [MARKET_TICKER], today)
        scores = fetch_factor_scores(cur, tickers, today)
        nav = fetch_nav(cur, today)

    values, stale = value_holdings(holdings, closes, today)
    if stale:
        job.note(f"no price in the last {MAX_DATA_AGE_DAYS} days, last recorded value used: {', '.join(stale)}")
    if nav is None:
        nav = sum(values.values())
        job.note("no recent portfolio snapshot, weights are shares of the long sleeve, not of NAV")
    if not nav > 0:
        raise RuntimeError("portfolio has no value to weight by")
    weights = {ticker: value / nav for ticker, value in values.items()}

    returns = adjusted.pct_change(fill_method=None).iloc[1:]
    holdings_returns = returns[[t for t in tickers if t in returns and t not in stale]]
    volatility = risk.portfolio_volatility_pct(holdings_returns, weights)
    if volatility is None:
        job.note("volatility and beta not reported: too little price history")

    beta = None
    market = returns[MARKET_TICKER].dropna() if MARKET_TICKER in returns else pd.Series(dtype=float)
    if market.empty or market.index[-1] < today - timedelta(days=MAX_DATA_AGE_DAYS):
        job.note(f"beta not reported: {MARKET_TICKER} prices are missing or old, run scripts/backfill_spy_price_history.py")
    else:
        beta = risk.portfolio_beta(holdings_returns, weights, market)

    result = {
        "portfolio_vol": volatility,
        "portfolio_beta": beta,
        "sector_concentration": risk.sector_weights_pct(weights, {h[0]: h[3] for h in holdings}),
        "factor_exposure": risk.factor_exposure(weights, scores),
        "top_correlated_clusters": risk.correlated_clusters(holdings_returns, weights, CLUSTER_THRESHOLD),
    }
    with conn:
        with conn.cursor() as cur:
            # Replace the day's row so a rerun doesn't add a second one.
            cur.execute("DELETE FROM portfolio_risk_snapshots WHERE snapshot_date = %s", (today,))
            cur.execute(
                """
                INSERT INTO portfolio_risk_snapshots
                    (snapshot_date, portfolio_vol, portfolio_beta, sector_concentration,
                     factor_exposure, top_correlated_clusters, run_type, run_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (today, volatility, beta, json.dumps(result["sector_concentration"]),
                 json.dumps(result["factor_exposure"]), json.dumps(result["top_correlated_clusters"]),
                 run_type, job.run_id),
            )
    job.note(f"aggregated {len(holdings)} long positions")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 6 portfolio risk aggregation.")
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--triggered-by", default=None)
    args = parser.parse_args()

    conn = get_connection()
    try:
        run_type = "manual" if args.manual else "cron"
        with JobRun(conn, stage="portfolio_risk", run_type=run_type, triggered_by=args.triggered_by) as job:
            result = run(conn, job, run_type)
        print(json.dumps(result, indent=2) if result else "No long positions, nothing to aggregate.")
        return 0
    except Exception as exc:
        print(f"ERROR: portfolio risk failed: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
