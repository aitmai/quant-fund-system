"""
Does the Stage 3 model find better stocks, or only more volatile ones?
A check on real prices that needs no database and no paid data.

    python scripts/check_label_volatility.py
    python scripts/check_label_volatility.py 2024-12-31 2025-12-31 --cache prices.pkl

It downloads the current S&P 500 members and their Yahoo adjusted closes,
rebuilds the weekly momentum and low-volatility z-scores with the functions
production uses, labels the top 10% by 21-trading-day forward return, and
runs walk_forward_evaluate() on the 36 months before each date. Allow about
a minute per date.

Limits, so the numbers are read for what they are:
  - Quality and value need point-in-time fundamentals, so they are left
    missing and the imputer drops them. This tests momentum and low
    volatility, not the full four-factor model.
  - Today's index members only. Companies that failed or were dropped are
    absent, which flatters volatile stocks, more so in earlier years.
  - No trading costs.
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.momentum_lowvol import MOMENTUM_MIN_ROWS, compute_momentum_and_lowvol
from src.scoring.monthly_features import FEATURE_COLUMNS, MONTHLY_TOP_DECILE_THRESHOLD
from src.scoring.walk_forward_eval import format_walk_forward_summary, walk_forward_evaluate
from src.scoring.zscore import sector_zscore
from src.universe.index_sources import fetch_sp500_constituents

WINDOW_MONTHS = 36
HORIZON_TRADING_DAYS = 21


def monthly_dataset(prices: pd.DataFrame, sectors: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    """build_monthly_dataset()'s columns, from a (date x ticker) price table.
    Nothing after as_of is used, including for labels."""
    prices = prices.loc[:as_of]
    first_month = as_of.replace(day=1) - pd.DateOffset(months=WINDOW_MONTHS)
    weeks = []
    for monday in pd.date_range(first_month, as_of, freq="W-MON"):
        row = prices.index.searchsorted(monday, side="right") - 1
        history = prices.iloc[max(0, row + 1 - MOMENTUM_MIN_ROWS): row + 1]
        panel = history.rename_axis(index="date", columns="ticker").stack().rename("price").reset_index()
        momentum, lowvol, _, _ = compute_momentum_and_lowvol(panel)
        week = pd.DataFrame({
            "momentum_z": pd.Series(sector_zscore(momentum, sectors), dtype=float),
            "lowvol_z": pd.Series(sector_zscore(lowvol, sectors), dtype=float),
        })
        end = row + HORIZON_TRADING_DAYS
        week["forward_return_pct"] = (
            (prices.iloc[end] / prices.iloc[row] - 1) * 100 if end < len(prices) else float("nan")
        )
        weeks.append(week.rename_axis("ticker").reset_index().assign(month=monday.replace(day=1)))

    dataset = pd.concat(weeks).groupby(["month", "ticker"], as_index=False).mean()
    dataset = dataset.dropna(subset=["forward_return_pct"])
    dataset["outperform_label"] = (
        dataset.groupby("month")["forward_return_pct"].rank(pct=True) >= MONTHLY_TOP_DECILE_THRESHOLD
    ).astype(int)
    return dataset.reindex(columns=["ticker", "month", *FEATURE_COLUMNS, "forward_return_pct", "outperform_label"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("as_of_dates", nargs="*", help="YYYY-MM-DD, default: today")
    parser.add_argument("--cache", type=Path, help="keep the downloaded prices in this file and reuse them")
    args = parser.parse_args()
    dates = [pd.Timestamp(d) for d in args.as_of_dates] or [pd.Timestamp.today().normalize()]
    warnings.filterwarnings("ignore", message="Skipping features without any observed values")

    if args.cache and args.cache.exists():
        prices, sectors = pd.read_pickle(args.cache)
    else:
        sectors = {c["ticker"].replace(".", "-"): c["sector"] for c in fetch_sp500_constituents()}
        start = min(dates) - pd.DateOffset(months=WINDOW_MONTHS + 14)
        prices = yf.download(list(sectors), start=start, auto_adjust=False, progress=False)["Adj Close"]
        if args.cache:
            pd.to_pickle((prices, sectors), args.cache)

    for as_of in dates:
        print(f"\nAs of {as_of:%Y-%m-%d}, {prices.shape[1]} tickers")
        print(format_walk_forward_summary(walk_forward_evaluate(monthly_dataset(prices, sectors, as_of))))


if __name__ == "__main__":
    main()
