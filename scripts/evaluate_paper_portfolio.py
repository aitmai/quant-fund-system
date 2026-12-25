"""Evaluate the out-of-sample ranking signal as a cost-aware paper portfolio."""

import argparse
import sys
from dataclasses import asdict
from datetime import date

import pandas as pd

sys.path.insert(0, ".")

from src.db import get_connection
from src.scoring.evaluation import walk_forward_evaluate
from src.scoring.monthly_features import FEATURE_COLUMNS, fetch_monthly_features
from src.scoring.paper_portfolio import (
    build_monthly_return_dataset,
    evaluate_monthly_portfolio,
)

TRAINING_WINDOW_MONTHS = 36


def _fetch_adjusted_prices(conn, tickers, start_date, end_date):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT ticker, date, adj_close
            FROM price_history
            WHERE ticker = ANY(%s) AND date > %s AND date <= %s
            ORDER BY date, ticker
            """,
            (tickers, start_date, end_date),
        )
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["ticker", "date", "adj_close"])


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 3 out-of-sample scores with daily adjusted-close returns."
    )
    parser.add_argument("--as-of-date", help="Data cutoff, YYYY-MM-DD (defaults to today).")
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="Trading cost in basis points per one-way traded notional (default: 10).",
    )
    parser.add_argument(
        "--top-fraction",
        type=float,
        default=0.10,
        help="Fraction of the scored universe held in the signal portfolio (default: 0.10).",
    )
    args = parser.parse_args()
    as_of_date = date.fromisoformat(args.as_of_date) if args.as_of_date else date.today()

    conn = get_connection()
    try:
        features = fetch_monthly_features(conn, as_of_date, months_back=TRAINING_WINDOW_MONTHS)
        if features.empty:
            raise ValueError("no monthly features are available for this cutoff")
        first_month_end = (
            pd.to_datetime(features["month"]).min().to_period("M").end_time.normalize().date()
        )
        prices = _fetch_adjusted_prices(
            conn,
            sorted(features["ticker"].unique()),
            first_month_end,
            as_of_date,
        )
        dataset, excluded_rows = build_monthly_return_dataset(features, prices)
        if dataset.empty:
            raise ValueError("not enough monthly price history to build completed return labels")

        result = walk_forward_evaluate(dataset, FEATURE_COLUMNS)
        if len(result.predictions) == 0:
            raise ValueError("walk-forward evaluation produced no out-of-sample predictions")
        predictions = pd.DataFrame(asdict(prediction) for prediction in result.predictions)
        if predictions["ticker"].isna().any():
            raise ValueError("paper-portfolio evaluation requires ticker identifiers")
        if predictions["month"].nunique() < 2:
            raise ValueError("at least two out-of-sample months are required to measure returns")

        comparison = evaluate_monthly_portfolio(
            predictions[["month", "ticker", "score"]],
            prices,
            top_fraction=args.top_fraction,
            cost_bps=args.cost_bps,
        )
    finally:
        conn.close()

    print("Out-of-sample paper portfolio (not a full backtest)")
    print(f"  walk-forward folds: {len(result.folds)}")
    print(f"  skipped metric folds: {len(result.skipped_folds)}")
    print(f"  OOS stock-month predictions: {len(result.predictions)}")
    print(f"  ticker-month rows omitted for missing endpoint prices: {excluded_rows}")
    print(f"  one-way trading cost: {args.cost_bps:.2f} bps")
    summary = result.summary()
    if summary["mean_roc_auc"] is not None:
        print(f"  mean monthly ROC-AUC: {summary['mean_roc_auc']:.4f}")
        print(f"  mean top-decile precision: {summary['mean_precision_at_top']:.2%}")
        print(f"  mean top-decile base rate: {summary['mean_base_rate']:.2%}")
    for name, metrics in (
        ("Top-score portfolio", comparison.top_decile),
        ("Equal-weight baseline", comparison.equal_weight),
    ):
        print(f"  {name}:")
        print(f"    periods: {metrics.periods}")
        print(f"    net total return: {metrics.total_return:.2%}")
        print(f"    gross total return: {metrics.gross_total_return:.2%}")
        print(f"    maximum drawdown: {metrics.max_drawdown:.2%}")
        print(f"    transaction costs (fraction of initial NAV): {metrics.transaction_cost_paid:.2%}")
        if metrics.mean_period_return is not None:
            print(f"    mean period return: {metrics.mean_period_return:.2%}")
    print(
        "  net excess return vs equal-weight: "
        f"{comparison.top_decile.total_return - comparison.equal_weight.total_return:.2%}"
    )


if __name__ == "__main__":
    main()
