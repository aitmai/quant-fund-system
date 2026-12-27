"""
What does each hedge sizing rule do to the fund? (DESIGN.md §3 Hedge Sleeve)

Replays the SPY put rule (buy ~30-delta, ~37 DTE, roll at 7 DTE) over real
SPY and VIX history, sizing with the same functions the daily job uses:

  no hedge      90% SPY, 10% cash
  budget only   spend 10% of NAV on puts at every roll (the original rule)
  capped        the same, but never more puts than cover the stock

READ THIS BEFORE TRUSTING THE NUMBERS. Free data has no historical option
prices, so puts are priced with Black-Scholes using VIX as implied vol. That
is good enough to compare sizing rules that differ tenfold, NOT to estimate
what a real hedge would have earned. --vol-scale shows how much it matters.
Other simplifications: SPY stands in for the long sleeve, the VIX futures leg
is left out, cash and the risk-free rate are both 0%.

A rule that loses nearly everything can no longer afford one contract and so
stops hedging; "90% lost by" shows when, which its return per year hides.

Needs network, no database. Nothing is written to disk.

Usage:
    python scripts/study_hedge_sizing.py
    python scripts/study_hedge_sizing.py --start 2008-01-01 --end 2009-01-01
    python scripts/study_hedge_sizing.py --vol-scale 0.9
"""

import argparse
import sys
from statistics import NormalDist
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from src.hedge.black_scholes import put_price
from src.hedge.sizing import (
    STANDARD_EQUITY_OPTION_MULTIPLIER,
    contracts_for_target_allocation,
    size_put_hedge,
)

INITIAL_NAV = 1_000_000.0
STOCK_PCT, BUDGET_PCT = 0.90, 0.10
TARGET_DELTA, ENTRY_DTE, ROLL_DTE = 0.30, 37, 7
HALF_SPREAD = 0.01  # share of the premium lost on each option trade

RULES = {
    "no hedge": lambda nav, premium, spot: 0,
    "budget only": lambda nav, premium, spot: contracts_for_target_allocation(nav * BUDGET_PCT, premium),
    "capped": lambda nav, premium, spot: size_put_hedge(nav * BUDGET_PCT, premium, nav * STOCK_PCT, spot),
}


def strike_for_delta(spot: float, years: float, vol: float, delta: float = TARGET_DELTA) -> float:
    """The strike whose Black-Scholes put delta is -delta (zero rate)."""
    d1 = NormalDist().inv_cdf(1 - delta)
    return spot * np.exp(0.5 * vol**2 * years - d1 * vol * np.sqrt(years))


def simulate(prices: pd.DataFrame, rule, stock_pct: float = STOCK_PCT) -> pd.Series:
    """Daily NAV. `prices` is indexed by date with columns close (sets option
    prices), total_return (dividends included, drives the stock) and vol."""
    stock, cash, contracts, strike, expiry = 0.0, INITIAL_NAV, 0, 0.0, None
    previous_level, navs = None, []

    for day, close, level, vol in prices[["close", "total_return", "vol"]].itertuples():
        if previous_level is not None:
            stock *= level / previous_level
        previous_level = level

        days_left = (expiry - day).days if expiry is not None else 0
        shares = contracts * STANDARD_EQUITY_OPTION_MULTIPLIER
        put_value = shares * put_price(close, strike, max(days_left, 0) / 365, vol) if contracts else 0.0

        if days_left <= ROLL_DTE:
            nav = stock + cash + put_value * (1 - HALF_SPREAD)
            years = ENTRY_DTE / 365
            strike = strike_for_delta(close, years, vol)
            fair = put_price(close, strike, years, vol)
            expiry = day + pd.Timedelta(days=ENTRY_DTE)
            contracts = rule(nav, fair * (1 + HALF_SPREAD), close)
            shares = contracts * STANDARD_EQUITY_OPTION_MULTIPLIER
            stock = nav * stock_pct
            cash = nav - stock - shares * fair * (1 + HALF_SPREAD)
            put_value = shares * fair
        navs.append(stock + cash + put_value)

    return pd.Series(navs, index=prices.index)


def summarize(nav: pd.Series) -> dict:
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    ruined = nav.index[nav < 0.10 * nav.iloc[0]]
    return {
        "cagr": (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "final_nav": nav.iloc[-1],
        "ruined_on": ruined[0].date() if len(ruined) else None,
    }


def stock_pct_matching_drawdown(prices: pd.DataFrame, drawdown: float) -> Optional[float]:
    """Stock weight (rest cash, no puts) with the same worst drawdown, or
    None if even 100% stock never fell that far."""
    low, high = 0.0, 1.0
    if summarize(simulate(prices, RULES["no hedge"], high))["max_drawdown"] > drawdown:
        return None
    for _ in range(12):
        mid = (low + high) / 2
        if summarize(simulate(prices, RULES["no hedge"], mid))["max_drawdown"] > drawdown:
            low = mid
        else:
            high = mid
    return low


def fetch_prices(start: str, end: Optional[str] = None) -> pd.DataFrame:
    import yfinance as yf

    data = yf.download(["SPY", "^VIX"], start=start, end=end, auto_adjust=False, progress=False)
    prices = pd.DataFrame({
        "close": data["Close"]["SPY"],
        "total_return": data["Adj Close"]["SPY"],
        "vol": data["Close"]["^VIX"] / 100,
    }).dropna()
    if prices.empty:
        raise RuntimeError("No SPY/VIX prices returned")
    return prices


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare hedge sizing rules on real SPY/VIX history.")
    parser.add_argument("--start", default="1993-02-01")
    parser.add_argument("--end", default=None, help="exclusive; defaults to today")
    parser.add_argument("--vol-scale", type=float, default=1.0, help="multiply VIX by this when pricing puts")
    args = parser.parse_args()

    prices = fetch_prices(args.start, args.end)
    prices["vol"] *= args.vol_scale
    print(f"{prices.index[0].date()} to {prices.index[-1].date()}, puts priced at {args.vol_scale:g} x VIX\n")

    print(f"{'rule':<26}{'return/yr':>10}{'worst drop':>12}{'$1M becomes':>16}{'90% lost by':>14}")
    results = {name: summarize(simulate(prices, rule)) for name, rule in RULES.items()}
    weight = stock_pct_matching_drawdown(prices, results["capped"]["max_drawdown"])
    if weight is not None:
        results[f"{weight:.0%} SPY, rest cash"] = summarize(simulate(prices, RULES["no hedge"], weight))
    for name, r in results.items():
        print(f"{name:<26}{r['cagr']:>10.1%}{r['max_drawdown']:>12.1%}{r['final_nav']:>16,.0f}{str(r['ruined_on'] or '-'):>14}")
    if weight is not None:
        print("\nThe last row has no puts, just the stock weight with the capped rule's worst drop.")
    else:
        print("\nThe capped rule's worst drop was deeper than holding 100% SPY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
