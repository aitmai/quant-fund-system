"""
Run the label study (src/scoring/label_study.py) on free Yahoo prices.
Needs no database or key, and changes nothing in the live pipeline.

    python scripts/evaluate_label_basis.py --cache ~/label_study_prices.pkl

The download takes about a minute. --cache keeps it for reruns and must point
outside the repo (DESIGN.md §8.4).
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.scoring.label_study import (
    HORIZON,
    build_panel,
    label_difference,
    summarise,
    walk_forward_scores,
    winner_rate_by_volatility,
)
from src.universe.index_sources import WIKIPEDIA_SP500_URL, _WIKIPEDIA_HEADERS

START, END = "2010-01-01", "2024-12-31"


def parse_constituents(html: str) -> pd.DataFrame:
    """ticker (Yahoo spelling), sector and the date each stock joined the index."""
    table = BeautifulSoup(html, "html.parser").find("table", id="constituents")
    rows = [[cell.get_text(strip=True) for cell in tr.find_all(["th", "td"])] for tr in table.find_all("tr")]
    raw = pd.DataFrame(rows[1:], columns=[name.replace(" ", "") for name in rows[0]])
    return pd.DataFrame({
        "ticker": raw["Symbol"].str.replace(".", "-", regex=False),
        "sector": raw["GICSSector"],
        "joined": pd.to_datetime(raw["Dateadded"].str[:10], errors="coerce"),
    })


def load_data(cache):
    if cache and cache.exists():
        return pd.read_pickle(cache)
    response = requests.get(WIKIPEDIA_SP500_URL, headers=_WIKIPEDIA_HEADERS, timeout=30)
    response.raise_for_status()
    stocks = parse_constituents(response.text)
    prices = yf.download([*stocks["ticker"], "SPY"], start=START, end="2025-01-01",
                         auto_adjust=False, progress=False, timeout=15)["Adj Close"]
    missing = prices.columns[prices.isna().all()].tolist()
    if missing:
        print(f"WARNING: no prices for {len(missing)} tickers: {missing}", file=sys.stderr)
    if cache:
        pd.to_pickle((stocks, prices), cache)
    return stocks, prices


def format_table(table: pd.DataFrame) -> str:
    def cell(value, percent):
        mean, error = value
        return f"{mean * 100:+.2f}% ({error * 100:.2f})" if percent else f"{mean:+.3f} ({error:.3f})"

    shown = pd.DataFrame({
        column: table[column].map(lambda v, p=not column.startswith("vol"): cell(v, p))
        for column in ("raw", "raw_net", "beta_adj", "beta_adj_net", "vol_adj", "vol_adj_net")
    })
    for column in ("turnover", "overlap_volatility", "overlap_sector_volatility", "overlap_calmest"):
        shown[column] = table[column].map("{:.0%}".format)
    return shown.T.to_string()


def main():
    parser = argparse.ArgumentParser(description="Compare the current and volatility-adjusted Stage 3 labels.")
    parser.add_argument("--cache", type=Path, help="keep downloaded prices in this file, outside the repo")
    args = parser.parse_args()
    if args.cache and REPO in args.cache.expanduser().resolve().parents:
        parser.error("--cache must be outside the repo (DESIGN.md §8.4)")

    stocks, prices = load_data(args.cache.expanduser() if args.cache else None)
    prices = prices.loc[prices["SPY"].notna()].loc[:END]
    spy = prices.pop("SPY")
    market = spy.shift(-HORIZON) / spy - 1
    sectors = dict(zip(stocks["ticker"], stocks["sector"]))
    joined = dict(zip(stocks["ticker"], stocks["joined"]))

    print("Per month, standard errors in brackets. 'net' is after costs. Exploratory: see label_study.py.")
    for title, dates in (("HEADLINE: stocks counted only after joining the index", joined),
                         ("For comparison: today's members in every year", None)):
        scored = walk_forward_scores(build_panel(prices, sectors, dates))
        table = summarise(scored, market)
        days = scored["date"]
        print(f"\n=== {title} ===")
        print(f"{days.nunique()} test months, {days.min().date()} to {days.max().date()}, "
              f"{len(scored) / days.nunique():.0f} stocks a month on average")
        print(format_table(table))
        for name, (mean, error) in (("Adjusted label", table.loc["Model, adjusted label", "beta_adj_net"]),
                                    ("Adjusted minus current label", label_difference(scored, market))):
            print(f"{name}, beta-adjusted after costs: {mean * 100:+.2f}% a month, 95% range "
                  f"{(mean - 1.96 * error) * 100:+.2f}% to {(mean + 1.96 * error) * 100:+.2f}%")
        print("Winner rate by volatility fifth (1 = calmest):")
        print((winner_rate_by_volatility(scored) * 100).round(1).T.to_string())
    print("\nCompanies that have left the index are missing from both, so survivorship bias remains.")


if __name__ == "__main__":
    main()
