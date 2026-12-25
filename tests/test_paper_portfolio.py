import unittest

import pandas as pd

from src.scoring.paper_portfolio import (
    build_monthly_return_dataset,
    evaluate_monthly_portfolio,
)


def _inputs():
    predictions = pd.DataFrame([
        {"month": "2025-01-01", "ticker": ticker, "score": score}
        for ticker, score in [("A", 4.0), ("B", 3.0), ("C", 2.0), ("D", 1.0)]
    ] + [
        {"month": "2025-02-01", "ticker": ticker, "score": score}
        for ticker, score in [("A", 4.0), ("B", 3.0), ("C", 2.0), ("D", 1.0)]
    ])
    prices = pd.DataFrame([
        {"date": "2025-02-03", "ticker": ticker, "adj_close": 100.0}
        for ticker in ("A", "B", "C", "D")
    ] + [
        {"date": "2025-02-04", "ticker": ticker, "adj_close": value}
        for ticker, value in [("A", 110.0), ("B", 100.0), ("C", 100.0), ("D", 100.0)]
    ] + [
        {"date": "2025-03-03", "ticker": ticker, "adj_close": value}
        for ticker, value in [("A", 110.0), ("B", 100.0), ("C", 100.0), ("D", 100.0)]
    ] + [
        {"date": "2025-04-01", "ticker": ticker, "adj_close": value}
        for ticker, value in [("A", 110.0), ("B", 100.0), ("C", 100.0), ("D", 100.0)]
    ])
    return predictions, prices


class TestPaperPortfolio(unittest.TestCase):
    def test_training_labels_match_non_overlapping_rebalance_returns(self):
        _predictions, prices = _inputs()
        features = pd.DataFrame([
            {"month": month, "ticker": ticker, "momentum_z": float(index)}
            for month in ("2025-01-01", "2025-02-01", "2025-03-01")
            for index, ticker in enumerate(("A", "B", "C", "D"))
        ])
        dataset, excluded = build_monthly_return_dataset(features, prices)

        self.assertEqual(excluded, 0)
        self.assertEqual(
            sorted(dataset["month"].astype(str).unique()),
            ["2025-01-01", "2025-02-01"],
        )
        january = dataset[dataset["month"] == pd.Timestamp("2025-01-01")].set_index("ticker")
        self.assertAlmostEqual(january.loc["A", "forward_return_pct"], 10.0)
        self.assertEqual(january.loc["A", "outperform_label"], 1)
        february = dataset[dataset["month"] == pd.Timestamp("2025-02-01")].set_index("ticker")
        self.assertAlmostEqual(february.loc["A", "forward_return_pct"], 0.0)

    def test_costs_and_drawdown_use_daily_prices_not_forward_labels(self):
        predictions, prices = _inputs()
        result = evaluate_monthly_portfolio(
            predictions, prices, top_fraction=0.25, cost_bps=100
        )

        # The top-scored name rises 10% between rebalances. Initial purchase
        # and final liquidation each cost 1%, yielding 7.811% net.
        self.assertAlmostEqual(result.top_decile.gross_total_return, 0.10)
        self.assertAlmostEqual(result.top_decile.total_return, 0.07811)
        self.assertAlmostEqual(result.top_decile.transaction_cost_paid, 0.02089)
        self.assertAlmostEqual(result.top_decile.max_drawdown, 0.01)
        self.assertAlmostEqual(result.top_decile.mean_period_return, 0.0395)
        self.assertEqual(result.top_decile.periods, 2)
        self.assertEqual(result.equal_weight.periods, 2)

    def test_turnover_cost_charges_both_sides_of_a_rotation_once(self):
        predictions, prices = _inputs()
        prices.loc[prices["ticker"] == "A", "adj_close"] = 100.0
        predictions.loc[predictions["month"] == "2025-02-01", "score"] = [
            1.0 if ticker == "A" else 4.0 if ticker == "B" else 0.0
            for ticker in predictions.loc[
                predictions["month"] == "2025-02-01", "ticker"
            ]
        ]
        result = evaluate_monthly_portfolio(
            predictions, prices, top_fraction=0.25, cost_bps=100
        )

        # A->B turnover is 100% one-way notional, not 200% from counting
        # buys and sells as separate cost bases.
        self.assertAlmostEqual(result.top_decile.gross_total_return, 0.0)
        self.assertAlmostEqual(result.top_decile.total_return, (0.99 ** 3) - 1)
        self.assertAlmostEqual(result.top_decile.transaction_cost_paid, 1 - 0.99 ** 3)

    def test_drawdown_tracks_the_net_daily_nav_path(self):
        predictions, prices = _inputs()
        prices.loc[
            (prices["date"] == "2025-03-03") & (prices["ticker"] == "A"),
            "adj_close",
        ] = 88.0
        prices.loc[
            (prices["date"] == "2025-04-01") & (prices["ticker"] == "A"),
            "adj_close",
        ] = 88.0
        result = evaluate_monthly_portfolio(
            predictions, prices, top_fraction=0.25, cost_bps=0
        )

        self.assertAlmostEqual(result.top_decile.gross_total_return, -0.12)
        self.assertAlmostEqual(result.top_decile.max_drawdown, 0.20)

    def test_tied_scores_select_by_ticker_and_comparison_is_deterministic(self):
        predictions, prices = _inputs()
        predictions["score"] = 1.0
        first = evaluate_monthly_portfolio(predictions, prices, top_fraction=0.25)
        second = evaluate_monthly_portfolio(
            predictions.sample(frac=1, random_state=7),
            prices.sample(frac=1, random_state=9),
            top_fraction=0.25,
        )
        self.assertEqual(first.top_decile, second.top_decile)
        self.assertEqual(first.execution_dates, second.execution_dates)

    def test_missing_price_for_held_ticker_fails_loudly(self):
        predictions, prices = _inputs()
        prices = prices[~((prices["date"] == "2025-02-04") & (prices["ticker"] == "A"))]
        with self.assertRaisesRegex(ValueError, "missing adjusted-close return"):
            evaluate_monthly_portfolio(predictions, prices, top_fraction=0.25)

    def test_invalid_predictions_and_costs_are_rejected(self):
        predictions, prices = _inputs()
        with self.assertRaisesRegex(ValueError, "one row per"):
            evaluate_monthly_portfolio(
                pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True), prices
            )
        with self.assertRaisesRegex(ValueError, "cost_bps"):
            evaluate_monthly_portfolio(predictions, prices, cost_bps=-1)

    def test_requires_a_following_execution_date(self):
        predictions, prices = _inputs()
        prices = prices[prices["date"] != "2025-04-01"]
        with self.assertRaisesRegex(ValueError, "do not extend past signal month end"):
            evaluate_monthly_portfolio(predictions, prices)


if __name__ == "__main__":
    unittest.main()
