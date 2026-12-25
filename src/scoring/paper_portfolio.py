"""Cost-aware paper-portfolio evaluation from out-of-sample model scores.

This is a diagnostic portfolio simulation, not the production backtest.
Signals are formed from month-level out-of-sample predictions, executed at
the first available close after month-end, and held until the next rebalance.
Returns come from adjusted daily closes, not the overlapping forward labels
used to train the ranking model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import pandas as pd

MONTHLY_TOP_DECILE_THRESHOLD = 0.90


@dataclass(frozen=True)
class PortfolioMetrics:
    total_return: float
    gross_total_return: float
    max_drawdown: float
    mean_period_return: float | None
    periods: int
    transaction_cost_paid: float


@dataclass(frozen=True)
class PaperPortfolioComparison:
    top_decile: PortfolioMetrics
    equal_weight: PortfolioMetrics
    execution_dates: Tuple[pd.Timestamp, ...]


def build_monthly_return_dataset(
    features: pd.DataFrame,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Attach non-overlapping, next-rebalance returns and monthly labels.

    Each month's feature snapshot is scored after month-end and held from
    the first available close after that month-end until the corresponding
    close after the following month-end. Rows without both endpoint prices
    are excluded and counted. The last feature month is unlabeled because
    its holding period has not ended yet.
    """
    missing_features = {"month", "ticker"} - set(features.columns)
    if missing_features:
        raise ValueError(f"features are missing columns: {sorted(missing_features)}")
    if features.empty:
        return features.assign(forward_return_pct=pd.Series(dtype=float),
                               outperform_label=pd.Series(dtype=int)), 0
    if features[["month", "ticker"]].isna().any().any():
        raise ValueError("features must not contain missing month/ticker values")

    market = _prepare_prices(prices)
    feature_rows = features.copy()
    try:
        feature_rows["month"] = pd.to_datetime(
            feature_rows["month"], errors="raise"
        ).dt.to_period("M")
    except (TypeError, ValueError) as exc:
        raise ValueError("feature months must be valid dates") from exc
    feature_rows["ticker"] = feature_rows["ticker"].astype(str)
    if feature_rows[["month", "ticker"]].duplicated().any():
        raise ValueError("features must contain one row per (month, ticker)")

    months = sorted(feature_rows["month"].unique())
    calendar = pd.DatetimeIndex(market["date"].unique()).sort_values()
    entry_dates = {}
    for month in months:
        future_dates = calendar[calendar > month.end_time.normalize()]
        if not future_dates.empty:
            entry_dates[month] = future_dates[0]

    available_months = [month for month in months if month in entry_dates]
    if len(available_months) < 2:
        return feature_rows.iloc[0:0].assign(
            forward_return_pct=pd.Series(dtype=float),
            outperform_label=pd.Series(dtype=int),
        ), 0

    wide_prices = market.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    rows = []
    excluded = 0
    for month, next_month in zip(available_months, available_months[1:]):
        start_date, end_date = entry_dates[month], entry_dates[next_month]
        month_features = feature_rows.loc[feature_rows["month"] == month]
        for row in month_features.to_dict("records"):
            ticker = row["ticker"]
            start_price = wide_prices.at[start_date, ticker] if ticker in wide_prices else None
            end_price = wide_prices.at[end_date, ticker] if ticker in wide_prices else None
            if pd.isna(start_price) or pd.isna(end_price):
                excluded += 1
                continue
            row["forward_return_pct"] = float((end_price / start_price - 1) * 100.0)
            rows.append(row)

    dataset = pd.DataFrame(rows)
    if dataset.empty:
        dataset["outperform_label"] = pd.Series(dtype=int)
        return dataset, excluded
    dataset["outperform_label"] = (
        dataset.groupby("month")["forward_return_pct"]
        .rank(pct=True, method="average")
        .ge(MONTHLY_TOP_DECILE_THRESHOLD)
        .astype(int)
    )
    dataset["month"] = dataset["month"].dt.to_timestamp()
    return dataset, excluded


def evaluate_monthly_portfolio(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    top_fraction: float = 0.10,
    cost_bps: float = 10.0,
) -> PaperPortfolioComparison:
    """Compare a monthly top-score portfolio with an equal-weight baseline.

    `predictions` must contain one out-of-sample `score` for each
    (month, ticker), and `prices` must contain adjusted daily closes for
    those tickers through the close after the following month-end. A score
    for month M is executed at the first available price date after M ends
    and held through the first available close after the next month-end.
    The final portfolio is liquidated at that terminal close.

    Transaction costs are charged in basis points on one-way turnover
    (half the sum of absolute weight changes, including cash). Both
    portfolios use the same cost assumption. Missing prices during a held
    period raise an error rather than silently understating risk.
    """
    _validate_inputs(predictions, prices, top_fraction, cost_bps)

    signals = predictions.copy()
    signals["month"] = pd.to_datetime(signals["month"]).dt.to_period("M")
    signals["ticker"] = signals["ticker"].astype(str)
    signals["score"] = pd.to_numeric(signals["score"], errors="raise").astype(float)

    market = _prepare_prices(prices)

    months = sorted(signals["month"].unique())
    calendar = pd.DatetimeIndex(market["date"].unique()).sort_values()
    entry_dates = tuple(
        _next_trading_date(calendar, month.end_time.normalize())
        for month in months
    )
    terminal_date = _next_trading_date(
        calendar, (months[-1] + 1).end_time.normalize()
    )
    execution_dates = entry_dates + (terminal_date,)
    if len(set(execution_dates)) != len(execution_dates):
        raise ValueError("multiple signal months map to the same execution date")

    wide_prices = market.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    daily_returns = wide_prices.pct_change(fill_method=None)
    strategies = []
    benchmarks = []
    for month in months:
        month_signals = signals.loc[signals["month"] == month]
        ranked = month_signals.sort_values(["score", "ticker"], ascending=[False, True])
        top_n = max(1, math.ceil(top_fraction * len(ranked)))
        selected = ranked.head(top_n)["ticker"].tolist()
        strategies.append({ticker: 1.0 / len(selected) for ticker in selected})

        universe = sorted(month_signals["ticker"].tolist())
        benchmarks.append({ticker: 1.0 / len(universe) for ticker in universe})

    strategy_metrics = _simulate(strategies, execution_dates, daily_returns, cost_bps)
    benchmark_metrics = _simulate(benchmarks, execution_dates, daily_returns, cost_bps)
    return PaperPortfolioComparison(
        top_decile=strategy_metrics,
        equal_weight=benchmark_metrics,
        execution_dates=execution_dates,
    )


def _validate_inputs(predictions, prices, top_fraction, cost_bps):
    missing_predictions = {"month", "ticker", "score"} - set(predictions.columns)
    if missing_predictions:
        raise ValueError(f"predictions are missing columns: {sorted(missing_predictions)}")
    missing_prices = {"date", "ticker", "adj_close"} - set(prices.columns)
    if missing_prices:
        raise ValueError(f"prices are missing columns: {sorted(missing_prices)}")
    if predictions.empty:
        raise ValueError("predictions must not be empty")
    if prices.empty:
        raise ValueError("prices must not be empty")
    if not math.isfinite(top_fraction) or not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    if not math.isfinite(cost_bps) or not 0 <= cost_bps < 10_000:
        raise ValueError("cost_bps must be finite and in [0, 10000)")
    if predictions[["month", "ticker", "score"]].isna().any().any():
        raise ValueError("predictions must not contain missing values")
    try:
        pd.to_datetime(predictions["month"], errors="raise")
        pd.to_datetime(prices["date"], errors="raise")
        scores = pd.to_numeric(predictions["score"], errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction months, scores, and price dates must be valid") from exc
    if not scores.map(math.isfinite).all():
        raise ValueError("prediction scores must be finite")
    if prices[["date", "ticker", "adj_close"]].isna().any().any():
        raise ValueError("prices must not contain missing values")

    normalized_months = pd.to_datetime(predictions["month"]).dt.to_period("M")
    if pd.DataFrame({"month": normalized_months, "ticker": predictions["ticker"]}).duplicated().any():
        raise ValueError("predictions must contain one row per (month, ticker)")


def _prepare_prices(prices):
    missing = {"date", "ticker", "adj_close"} - set(prices.columns)
    if missing:
        raise ValueError(f"prices are missing columns: {sorted(missing)}")
    if prices.empty:
        raise ValueError("prices must not be empty")
    market = prices[["date", "ticker", "adj_close"]].copy()
    market["date"] = pd.to_datetime(market["date"], errors="raise").dt.normalize()
    market["ticker"] = market["ticker"].astype(str)
    market["adj_close"] = pd.to_numeric(market["adj_close"], errors="raise").astype(float)
    if market[["date", "ticker", "adj_close"]].isna().any().any():
        raise ValueError("prices must not contain missing values")
    if market[["date", "ticker"]].duplicated().any():
        raise ValueError("prices must contain one row per (date, ticker)")
    if not market["adj_close"].map(math.isfinite).all() or (market["adj_close"] <= 0).any():
        raise ValueError("adj_close values must be finite and positive")
    return market


def _next_trading_date(calendar: pd.DatetimeIndex, month_end: pd.Timestamp) -> pd.Timestamp:
    future_dates = calendar[calendar > month_end]
    if future_dates.empty:
        raise ValueError(f"prices do not extend past signal month end {month_end.date()}")
    return future_dates[0]


def _simulate(targets, execution_dates, daily_returns, cost_bps):
    cost_rate = cost_bps / 10_000
    nav = 1.0
    gross_nav = 1.0
    peak = nav
    max_drawdown = 0.0
    fees_paid = 0.0
    weights = {}
    period_start_nav = None
    period_returns = []
    rebalance_by_date = {execution_dates[i]: i for i in range(len(execution_dates))}
    start_date, end_date = execution_dates[0], execution_dates[-1]
    dates = daily_returns.index[
        (daily_returns.index >= start_date) & (daily_returns.index <= end_date)
    ]
    if start_date not in dates or end_date not in dates:
        raise ValueError("daily prices must include every execution date")

    for current_date in dates:
        if weights:
            asset_returns = daily_returns.loc[current_date, list(weights)]
            if asset_returns.isna().any():
                missing = asset_returns[asset_returns.isna()].index.tolist()
                raise ValueError(
                    f"missing adjusted-close return for held ticker(s) on "
                    f"{current_date.date()}: {missing}"
                )
            portfolio_return = sum(weights[ticker] * float(asset_returns[ticker]) for ticker in weights)
            if portfolio_return <= -1:
                raise ValueError(f"portfolio value reached zero on {current_date.date()}")
            nav *= 1 + portfolio_return
            gross_nav *= 1 + portfolio_return
            weights = {
                ticker: weight * (1 + float(asset_returns[ticker])) / (1 + portfolio_return)
                for ticker, weight in weights.items()
            }

        rebalance_index = rebalance_by_date.get(current_date)
        if rebalance_index is not None:
            if rebalance_index == 0:
                period_start_nav = nav
            if rebalance_index >= len(targets):
                target = {}
            else:
                target = targets[rebalance_index]
            turnover = _one_way_turnover(weights, target)
            fee = nav * cost_rate * turnover
            fees_paid += fee
            nav -= fee
            weights = dict(target)
            if rebalance_index > 0:
                period_returns.append(nav / period_start_nav - 1)
                period_start_nav = nav

        peak = max(peak, nav)
        max_drawdown = max(max_drawdown, (peak - nav) / peak)

    return PortfolioMetrics(
        total_return=nav - 1,
        gross_total_return=gross_nav - 1,
        max_drawdown=max_drawdown,
        mean_period_return=(sum(period_returns) / len(period_returns)) if period_returns else None,
        periods=len(targets),
        transaction_cost_paid=fees_paid,
    )


def _one_way_turnover(current, target):
    tickers = set(current) | set(target)
    current_cash = 1.0 - sum(current.values())
    target_cash = 1.0 - sum(target.values())
    return 0.5 * (
        sum(abs(current.get(ticker, 0.0) - target.get(ticker, 0.0)) for ticker in tickers)
        + abs(current_cash - target_cash)
    )
