"""
Study: does the horizon-matched GARCH forecast actually beat the
one-day forecast at the job the hedge sleeve uses it for?

Hypothesis: the average-over-the-put's-life forecast
(garch_forecast_over_horizon_annualized) predicts SPY's realized
volatility over the NEXT ~21 trading days (a 30-DTE put's life) better
than tomorrow's one-day forecast (garch_forecast_annualized), and the
two differ most when volatility is far from normal.

Method (walk-forward, no look-ahead): on each evaluation date the model
is fitted only on returns up to and including that date, both forecasts
are made, and each is scored against the volatility SPY then actually
realized over the following `--horizon-days` sessions.

Read-only: prints a table, writes nothing to the database or to disk
(DESIGN.md §8.4). Prices come straight from yfinance so the study runs
without a database.

Limits worth keeping in mind when reading the output:
  - One asset, one sample period — a few hundred dates at most, and far
    fewer independent ones, because consecutive forward windows overlap.
    The `--step-days` = `--horizon-days` run has no overlap but only a
    few dozen points.
  - "Realized volatility over the next 21 days" is itself a noisy
    estimate of true volatility, so neither forecast can score well in
    absolute terms; only the comparison between them is meaningful.
  - It scores the forecast against realized vol, not against option
    prices. It says nothing about whether buying puts when implied vol
    looks cheap on this measure makes money — that needs historical
    option chains, which DESIGN.md §12 defers.

Result when run on 2027-01-01 (SPY prices 2017-01-04 to 2026-12-31; the
first two years are training only, so forecasts are scored from January
2019 to November 2026; 21-day horizon, a forecast every 5 days, 398
dates). Error against the volatility then realized:

                     RMSE (vol pts)        QLIKE            over-horizon
                     one-day  over-hor.    one-day over-hor.  closer on
    all dates          9.85     9.45       0.521   0.433      47%
    calm fifth         9.28     8.58       1.222   0.772      69%
    middle 3 fifths    6.28     6.42       0.323   0.318      36%
    stressed fifth    16.72    15.76       0.408   0.439      59%

How to read it:
  - The change is mostly a shift UP, not a symmetric correction. The
    one-day forecast is the lower of the two on 80% of dates (by 1.1 vol
    points on an ordinary day, 2.2 in calm markets) and the higher one
    only in stressed markets (by 1.4 on average, up to 11.6).
  - The clear, robust gain is in calm markets: better on RMSE, MAE and
    QLIKE, and closer on 69% of dates. There the one-day forecast
    under-predicts by 4.3 points on average and the over-horizon one by
    2.1.
  - The overall RMSE gain (~4%) is NOT statistically distinguishable
    from zero. On the non-overlapping sample (--step-days 21, 95 dates)
    the paired t-statistic is 0.72, and RMSE is 10.62 vs 10.31. Remove
    the five dates where the two forecasts' errors differ most (four in
    Feb-Apr 2020, one in Apr 2025) and the 5-day figures become 7.89 vs
    7.62; on the non-overlapping sample, 6.41 vs 6.36.
  - In ordinary markets the over-horizon forecast is slightly worse on
    RMSE, because it runs about a point higher and realized volatility
    over the period was, on average, a little below both forecasts
    (mean bias +0.24 one-day, +1.07 over-horizon).
  - In stressed markets it is better on RMSE but slightly worse on
    QLIKE, so that result depends on the loss used.

So this study supports the change as a fix to what is being compared,
with a real accuracy gain in calm markets. It does not show that the
over-horizon forecast is a better forecast overall.

Usage:
    python scripts/study_garch_horizon.py
    python scripts/study_garch_horizon.py --years 10 --step-days 21
"""

import argparse
import sys

sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from src.hedge.volatility import (
    TRADING_DAYS_PER_YEAR,
    daily_returns_pct,
    garch_forecast_annualized,
    garch_forecast_over_horizon_annualized,
)

MIN_TRAINING_DAYS = 504  # two years of returns before the first forecast


def walk_forward(returns_pct: pd.Series, horizon_days: int, step_days: int) -> pd.DataFrame:
    """One row per evaluation date: both forecasts made from data up to
    that date, and the volatility realized over the following
    `horizon_days` sessions. Dates where either fit fails are skipped."""
    rows = []
    last_start = len(returns_pct) - horizon_days
    for end in range(MIN_TRAINING_DAYS, last_start + 1, step_days):
        history = returns_pct.iloc[:end]
        future = returns_pct.iloc[end:end + horizon_days]
        one_day = garch_forecast_annualized(history, horizon=1)
        over_horizon = garch_forecast_over_horizon_annualized(history, horizon_days=horizon_days)
        if one_day is None or over_horizon is None:
            continue
        # Zero-mean realized vol, matching the zero-mean GARCH spec.
        realized = float(np.sqrt((future ** 2).mean()) / 100.0 * np.sqrt(TRADING_DAYS_PER_YEAR))
        rows.append({
            "date": history.index[-1],
            "one_day": one_day,
            "over_horizon": over_horizon,
            "realized_next": realized,
        })
    return pd.DataFrame(rows)


def _qlike(forecast_vol: pd.Series, realized_vol: pd.Series) -> float:
    """QLIKE loss on variances: mean(realized/forecast - ln(realized/
    forecast) - 1). Zero for a perfect forecast, lower is better. Used
    alongside RMSE because it is far less sensitive to the handful of
    extreme dates that dominate a squared-error comparison, and is the
    standard loss for ranking volatility forecasts against a noisy
    realized-variance target."""
    ratio = (realized_vol ** 2) / (forecast_vol ** 2)
    ratio = ratio[ratio > 0]
    if ratio.empty:
        return float("nan")
    return float((ratio - np.log(ratio) - 1).mean())


def summarize(results: pd.DataFrame) -> dict:
    gap = results["one_day"] - results["over_horizon"]
    err_one_day = results["one_day"] - results["realized_next"]
    err_horizon = results["over_horizon"] - results["realized_next"]
    return {
        "n": len(results),
        "mean_abs_gap": float(gap.abs().mean()),
        "max_abs_gap": float(gap.abs().max()),
        "mean_gap": float(gap.mean()),
        "share_one_day_below": float((gap < 0).mean()),
        "bias_one_day": float(err_one_day.mean()),
        "bias_over_horizon": float(err_horizon.mean()),
        "rmse_one_day": float(np.sqrt((err_one_day ** 2).mean())),
        "rmse_over_horizon": float(np.sqrt((err_horizon ** 2).mean())),
        "mae_one_day": float(err_one_day.abs().mean()),
        "mae_over_horizon": float(err_horizon.abs().mean()),
        "qlike_one_day": _qlike(results["one_day"], results["realized_next"]),
        "qlike_over_horizon": _qlike(results["over_horizon"], results["realized_next"]),
        "share_horizon_closer": float((err_horizon.abs() < err_one_day.abs()).mean()),
    }


def without_most_influential_dates(results: pd.DataFrame, top_n: int = 5) -> dict:
    """Re-scores both forecasts after removing the `top_n` dates on
    which their squared errors differ the most (in either direction).
    If the RMSE advantage shrinks or flips once a handful of dates are
    gone, the headline is a statement about those dates, not about the
    sample."""
    difference = (
        (results["one_day"] - results["realized_next"]) ** 2
        - (results["over_horizon"] - results["realized_next"]) ** 2
    )
    dropped = difference.abs().nlargest(top_n).index
    rest = results.drop(index=dropped)
    return {
        "dropped_dates": [results.loc[i, "date"] for i in dropped],
        "n": len(rest),
        "rmse_one_day": float(np.sqrt(((rest["one_day"] - rest["realized_next"]) ** 2).mean())) if len(rest) else float("nan"),
        "rmse_over_horizon": float(np.sqrt(((rest["over_horizon"] - rest["realized_next"]) ** 2).mean())) if len(rest) else float("nan"),
    }


def paired_t_statistic(results: pd.DataFrame) -> float:
    """t-statistic of the mean per-date squared-error improvement. Only
    a fair test when the forward windows do not overlap (step >= horizon)
    — with overlap the dates are not independent and this overstates the
    evidence. |t| below ~2 means the improvement is not distinguishable
    from zero at the usual 5% level."""
    improvement = (
        (results["one_day"] - results["realized_next"]) ** 2
        - (results["over_horizon"] - results["realized_next"]) ** 2
    )
    if len(improvement) < 2 or improvement.std(ddof=1) == 0:
        return float("nan")
    return float(improvement.mean() / (improvement.std(ddof=1) / np.sqrt(len(improvement))))


def _print_summary(label: str, stats: dict) -> None:
    print(f"\n{label}  (n={stats['n']})")
    if stats["n"] == 0:
        print("  no usable dates")
        return
    print(f"  gap between the two forecasts: mean |gap| {stats['mean_abs_gap']*100:.2f} vol pts, "
          f"max {stats['max_abs_gap']*100:.2f}, mean signed {stats['mean_gap']*100:+.2f}; "
          f"one-day is the lower one on {stats['share_one_day_below']*100:.0f}% of dates")
    print(f"  RMSE vs realized   one-day {stats['rmse_one_day']*100:.2f}   "
          f"over-horizon {stats['rmse_over_horizon']*100:.2f}   (vol pts, lower is better)")
    print(f"  MAE  vs realized   one-day {stats['mae_one_day']*100:.2f}   "
          f"over-horizon {stats['mae_over_horizon']*100:.2f}")
    print(f"  QLIKE              one-day {stats['qlike_one_day']:.3f}   "
          f"over-horizon {stats['qlike_over_horizon']:.3f}   (lower is better)")
    print(f"  mean bias          one-day {stats['bias_one_day']*100:+.2f}   "
          f"over-horizon {stats['bias_over_horizon']*100:+.2f}   (vol pts; + means forecast too high)")
    print(f"  over-horizon forecast was the closer one on {stats['share_horizon_closer']*100:.0f}% of dates")


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward comparison of one-day vs horizon-matched GARCH forecasts on SPY.")
    parser.add_argument("--years", type=int, default=10, help="Years of SPY history to download.")
    parser.add_argument("--horizon-days", type=int, default=21, help="Forecast horizon in trading days (21 ~ a 30-DTE put).")
    parser.add_argument("--step-days", type=int, default=5, help="Trading days between evaluation dates.")
    args = parser.parse_args()

    import yfinance as yf

    prices = yf.Ticker("SPY").history(period=f"{args.years}y", auto_adjust=True)["Close"].dropna()
    if prices.empty:
        print("ERROR: no SPY prices returned.", file=sys.stderr)
        return 1
    returns_pct = daily_returns_pct(prices)

    results = walk_forward(returns_pct, args.horizon_days, args.step_days)
    if results.empty:
        print("ERROR: not enough history to evaluate.", file=sys.stderr)
        return 1

    print(f"SPY {returns_pct.index[0].date()} to {returns_pct.index[-1].date()}, "
          f"horizon {args.horizon_days} trading days, a forecast every {args.step_days} days")
    _print_summary("All dates", summarize(results))

    # Cut-offs use the whole sample, so the bucket LABELS are not known
    # in real time. That affects only how dates are grouped for this
    # table, not either forecast.
    low, high = results["one_day"].quantile([0.2, 0.8])
    _print_summary("Calm (lowest fifth of one-day forecasts)", summarize(results[results["one_day"] <= low]))
    _print_summary("Normal (middle three fifths)", summarize(results[(results["one_day"] > low) & (results["one_day"] < high)]))
    _print_summary("Stressed (highest fifth of one-day forecasts)", summarize(results[results["one_day"] >= high]))

    trimmed = without_most_influential_dates(results)
    print(f"\nHow fragile is the RMSE headline?")
    print(f"  without the 5 dates where the two forecasts' errors differ most "
          f"({', '.join(str(pd.Timestamp(d).date()) for d in sorted(trimmed['dropped_dates']))}):")
    print(f"  RMSE one-day {trimmed['rmse_one_day']*100:.2f}   over-horizon {trimmed['rmse_over_horizon']*100:.2f}   (n={trimmed['n']})")
    overlap_note = "" if args.step_days >= args.horizon_days else "  (windows overlap: overstated, run with --step-days >= --horizon-days)"
    print(f"  paired t-statistic of the improvement: {paired_t_statistic(results):.2f}{overlap_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
