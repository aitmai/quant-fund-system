import math
import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.scoring.candidate_features import (
    ALL_CANDIDATES,
    BENCHMARK,
    FLOW_COLS,
    FUND_CANDIDATES,
    PRICE_CANDIDATES,
    TRADING_DAYS_PER_YEAR,
    add_size,
    fundamental_candidates,
    one_ticker_fundamentals,
    price_candidates,
    zscore_candidates,
)
from src.scoring.monthly_features import FEATURE_COLUMNS


def _daily_prices(ticker, close, dates=None, open_=None, high=None, low=None,
                  volume=None, adj_close=None):
    close = np.asarray(close, dtype=float)
    n = len(close)
    if dates is None:
        dates = pd.bdate_range("2024-01-01", periods=n)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    high = close if high is None else np.asarray(high, dtype=float)
    low = close if low is None else np.asarray(low, dtype=float)
    volume = np.full(n, 1000.0) if volume is None else np.asarray(volume, dtype=float)
    adj_close = close if adj_close is None else np.asarray(adj_close, dtype=float)
    return pd.DataFrame({
        "ticker": ticker,
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "adj_close": adj_close,
    })


def _fundamentals_sub():
    """8 quarterly report dates (2 full calendar years) with known flows and
    balances so every TTM ratio has an exact hand-computed expectation."""
    report_dates = pd.to_datetime([
        "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
        "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
    ])
    return pd.DataFrame({
        "ticker": "AAA",
        "report_date": report_dates,
        "revenue": [100, 110, 120, 130, 140, 150, 160, 170],
        "operating_income": [10, 12, 14, 16, 18, 20, 22, 24],
        "operating_cash_flow": [30, 31, 32, 33, 34, 35, 36, 37],
        "capex": [5, 6, 7, 8, 9, 10, 11, 12],
        "net_income": [15, 16, 17, 18, 19, 20, 21, 22],
        "eps": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "equity": [500, 502, 504, 506, 508, 510, 512, 570],
        "liabilities": [300, 310, 320, 330, 340, 350, 360, 430],
        "cash": [100, 110, 120, 130, 140, 150, 160, 170],
        "shares": [100, 100, 100, 100, 110, 110, 110, 125],
        "depreciation": [1] * 8,
        "interest_expense": [2] * 8,
        "income_tax": [3] * 8,
    })


class TestCandidateFeatureConstants(unittest.TestCase):
    def test_feature_columns_is_4_base_followed_by_all_candidate_zs(self):
        expected = ["momentum_z", "quality_z", "value_z", "lowvol_z"] + [
            c + "_z" for c in ALL_CANDIDATES
        ]
        self.assertEqual(FEATURE_COLUMNS, expected)
        self.assertEqual(len(FEATURE_COLUMNS), 30)

    def test_candidate_constants_match_30_feature_spec(self):
        self.assertEqual(BENCHMARK, "SPY")
        self.assertEqual(TRADING_DAYS_PER_YEAR, 252)
        self.assertEqual(len(PRICE_CANDIDATES), 14)
        self.assertEqual(len(FUND_CANDIDATES), 11)
        # ALL_CANDIDATES = 11 fundamentals + size + 14 price
        self.assertEqual(ALL_CANDIDATES, FUND_CANDIDATES + ["size"] + PRICE_CANDIDATES)
        self.assertEqual(len(ALL_CANDIDATES), 26)
        self.assertIn("eps", FLOW_COLS)
        self.assertIn("revenue", FLOW_COLS)


class TestPriceCandidates(unittest.TestCase):
    def test_price_candidates_output_columns_and_excludes_benchmark(self):
        n = 30
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = np.full(n, 105.0)
        prices = pd.concat([
            _daily_prices("AAA", close, dates=dates),
            _daily_prices("BBB", close + 10.0, dates=dates),
            _daily_prices("SPY", close + 300.0, dates=dates),
        ], ignore_index=True)

        out = price_candidates(prices, [dates[-1]])

        self.assertEqual(
            list(out.columns),
            ["month", "ticker"] + PRICE_CANDIDATES + ["close"],
        )
        # SPY is the benchmark only — never an output ticker.
        self.assertEqual(set(out["ticker"]), {"AAA", "BBB"})
        self.assertEqual(len(out), 2)
        aaa = out[out["ticker"] == "AAA"].iloc[0]
        self.assertAlmostEqual(aaa["close"], 105.0)

    def test_price_candidates_range_vol_20_matches_parkinson_formula(self):
        n = 420
        dates = pd.bdate_range("2024-01-01", periods=n)
        prices = pd.concat([
            _daily_prices("AAA", np.full(n, 105.0), dates=dates,
                          high=np.full(n, 110.0), low=np.full(n, 100.0)),
            _daily_prices("BBB", 100 + (np.arange(n) % 5), dates=dates),
            _daily_prices("SPY", 400 + (np.arange(n) % 3), dates=dates),
        ], ignore_index=True)

        out = price_candidates(prices, [dates[-1]])
        aaa = out[out["ticker"] == "AAA"].iloc[0]

        # constant high/low => rolling mean of log(high/low)^2 is log(1.1)^2
        expected = math.log(110.0 / 100.0) / (2.0 * math.sqrt(math.log(2.0))) * math.sqrt(252)
        self.assertAlmostEqual(aaa["range_vol_20"], expected, places=10)

    def test_price_candidates_gap_freq_counts_overnight_gaps_over_5pct(self):
        n = 420
        dates = pd.bdate_range("2024-01-01", periods=n)
        open_ = np.full(n, 100.0)
        # Three overnight gaps > 5% in the trailing 252-day window.
        open_[250] = 110.0
        open_[260] = 110.0
        open_[270] = 90.0
        prices = pd.concat([
            _daily_prices("AAA", np.full(n, 100.0), dates=dates, open_=open_,
                          high=np.full(n, 101.0), low=np.full(n, 99.0)),
            _daily_prices("BBB", 100 + (np.arange(n) % 4), dates=dates),
            _daily_prices("SPY", 400 + (np.arange(n) % 3), dates=dates),
        ], ignore_index=True)

        out = price_candidates(prices, [dates[-1]])
        aaa = out[out["ticker"] == "AAA"].iloc[0]

        self.assertAlmostEqual(aaa["gap_freq"], 3.0 / 252.0, places=12)

    def test_price_candidates_volume_trend_is_log_ratio_of_mean_volumes(self):
        n = 420
        dates = pd.bdate_range("2024-01-01", periods=n)
        volume = np.full(n, 100.0)
        volume[-20:] = 200.0
        close = 100.0 + (np.arange(n) % 2)
        prices = pd.concat([
            _daily_prices("AAA", close, dates=dates, volume=volume),
            _daily_prices("BBB", close + 5.0, dates=dates),
            _daily_prices("SPY", 400 + (np.arange(n) % 3), dates=dates),
        ], ignore_index=True)

        out = price_candidates(prices, [dates[-1]])
        aaa = out[out["ticker"] == "AAA"].iloc[0]

        mean_20 = 200.0
        mean_120 = (100.0 * 100.0 + 20.0 * 200.0) / 120.0
        self.assertAlmostEqual(aaa["volume_trend"], math.log(mean_20 / mean_120), places=10)

    def test_price_candidates_dist_52w_high_and_max_drawdown_252(self):
        n = 420
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = np.full(n, 100.0)
        close[381:391] = 80.0   # dips 20% then partially recovers
        close[391:] = 95.0      # ends 5% below the 52w high
        prices = pd.concat([
            _daily_prices("AAA", close, dates=dates),
            _daily_prices("BBB", 100 + (np.arange(n) % 4), dates=dates),
            _daily_prices("SPY", 400 + (np.arange(n) % 3), dates=dates),
        ], ignore_index=True)

        out = price_candidates(prices, [dates[-1]])
        aaa = out[out["ticker"] == "AAA"].iloc[0]

        # 95 vs 100 52w high => -0.05; worst peak-to-trough inside the year was -0.20
        self.assertAlmostEqual(aaa["dist_52w_high"], -0.05, places=12)
        self.assertAlmostEqual(aaa["max_drawdown_252"], -0.2, places=12)

    def test_price_candidates_empty_prices_returns_empty_with_columns(self):
        out = price_candidates(pd.DataFrame(
            columns=["ticker", "date", "open", "high", "low", "close", "volume", "adj_close"]
        ), [pd.Timestamp("2024-01-31")])

        self.assertTrue(out.empty)
        self.assertEqual(list(out.columns), ["month", "ticker"] + PRICE_CANDIDATES + ["close"])


class TestOneTickerFundamentals(unittest.TestCase):
    def setUp(self):
        self.feat = one_ticker_fundamentals(_fundamentals_sub())
        self.by_date = self.feat.set_index("report_date")

    def test_one_ticker_fundamentals_ttm_margins_match_hand_computed(self):
        last = self.by_date.loc[pd.Timestamp("2024-12-31")]

        # TTM(q4..q7): revenue 140+150+160+170=620; op income 18+20+22+24=84;
        # ocf 34+35+36+37=142; capex 9+10+11+12=42
        self.assertAlmostEqual(last["operating_margin"], 84.0 / 620.0, places=12)
        self.assertAlmostEqual(last["fcf_margin"], (142.0 - 42.0) / 620.0, places=12)
        self.assertAlmostEqual(last["capex_intensity"], 42.0 / 620.0, places=12)

    def test_one_ticker_fundamentals_balance_sheet_ratios_match_hand_computed(self):
        last = self.by_date.loc[pd.Timestamp("2024-12-31")]

        # assets = equity 570 + liabilities 430 = 1000; cash = 170;
        # TTM net income = 19+20+21+22 = 82; TTM ocf = 142; TTM revenue = 620
        self.assertAlmostEqual(last["asset_turnover"], 620.0 / 1000.0, places=12)
        self.assertAlmostEqual(last["cash_to_assets"], 170.0 / 1000.0, places=12)
        self.assertAlmostEqual(last["accruals"], (82.0 - 142.0) / 1000.0, places=12)

    def test_one_ticker_fundamentals_share_count_change(self):
        last = self.by_date.loc[pd.Timestamp("2024-12-31")]
        # shares 125 at q7 vs 100 four quarters earlier at q3
        self.assertAlmostEqual(last["share_count_change"], 125.0 / 100.0 - 1.0, places=12)

    def test_one_ticker_fundamentals_operating_margin_trend(self):
        last = self.by_date.loc[pd.Timestamp("2024-12-31")]
        # q7 margin 84/620 vs q3 margin (10+12+14+16)/(100+110+120+130) = 52/460
        self.assertAlmostEqual(last["operating_margin_trend"], 84.0 / 620.0 - 52.0 / 460.0, places=12)

    def test_one_ticker_fundamentals_q3_partial_ttm_and_missing_share_change(self):
        q3 = self.by_date.loc[pd.Timestamp("2023-12-31")]
        self.assertAlmostEqual(q3["operating_margin"], 52.0 / 460.0, places=12)
        # No report 4 quarters before q3 -> share_count_change is not computable
        self.assertTrue(pd.isna(q3["share_count_change"]))


class TestFundamentalCandidates(unittest.TestCase):
    def test_fundamental_candidates_merge_asof_attaches_latest_report_at_or_before_month(self):
        raw = _fundamentals_sub()
        months = [
            pd.Timestamp("2023-01-31"),  # before the first report
            pd.Timestamp("2024-01-31"),  # report 2023-12-31 (q3)
            pd.Timestamp("2024-03-31"),  # exact report date (q4)
            pd.Timestamp("2024-12-31"),  # report 2024-12-31 (q7)
        ]

        out = fundamental_candidates(raw, months)
        by_month = out.set_index("month")

        self.assertEqual(
            list(out.columns),
            ["month", "ticker"] + FUND_CANDIDATES + ["shares"],
        )
        self.assertEqual(out["ticker"].tolist(), ["AAA"] * 4)

        # before any report: backward merge finds nothing
        self.assertTrue(pd.isna(by_month.loc[pd.Timestamp("2023-01-31"), "operating_margin"]))
        self.assertTrue(pd.isna(by_month.loc[pd.Timestamp("2023-01-31"), "shares"]))

        # 2024-01-31 -> latest report at-or-before is 2023-12-31 (q3)
        self.assertAlmostEqual(
            by_month.loc[pd.Timestamp("2024-01-31"), "operating_margin"], 52.0 / 460.0, places=12
        )
        self.assertAlmostEqual(by_month.loc[pd.Timestamp("2024-01-31"), "shares"], 100.0)

        # 2024-03-31 -> exact report q4: TTM (12+14+16+18=60)/(110+120+130+140=500)
        self.assertAlmostEqual(
            by_month.loc[pd.Timestamp("2024-03-31"), "operating_margin"], 60.0 / 500.0, places=12
        )
        # shares 110 at q4 vs 100 at q0
        self.assertAlmostEqual(by_month.loc[pd.Timestamp("2024-03-31"), "shares"], 110.0)
        self.assertAlmostEqual(
            by_month.loc[pd.Timestamp("2024-03-31"), "share_count_change"], 0.1, places=12
        )

        # 2024-12-31 -> q7
        self.assertAlmostEqual(
            by_month.loc[pd.Timestamp("2024-12-31"), "operating_margin"], 84.0 / 620.0, places=12
        )
        self.assertAlmostEqual(by_month.loc[pd.Timestamp("2024-12-31"), "shares"], 125.0)
        self.assertAlmostEqual(
            by_month.loc[pd.Timestamp("2024-12-31"), "share_count_change"], 0.25, places=12
        )

    def test_fundamental_candidates_empty_raw_returns_empty_with_columns(self):
        out = fundamental_candidates(
            pd.DataFrame(columns=["ticker", "report_date"] + FLOW_COLS),
            [pd.Timestamp("2024-01-31")],
        )

        self.assertTrue(out.empty)
        self.assertEqual(
            list(out.columns), ["month", "ticker"] + FUND_CANDIDATES + ["shares"]
        )


class TestAddSize(unittest.TestCase):
    def test_add_size_log_market_cap_nan_guards_and_no_input_mutation(self):
        panel = pd.DataFrame({
            "shares": [100.0, 0.0, 100.0, -5.0, None],
            "close": [50.0, 50.0, 0.0, 50.0, 50.0],
        })

        out = add_size(panel)

        self.assertAlmostEqual(out["size"].iloc[0], math.log(100.0 * 50.0), places=12)
        for i in range(1, 5):
            self.assertTrue(math.isnan(out["size"].iloc[i]), f"row {i} should be NaN")
        # input panel must not gain a `size` column
        self.assertNotIn("size", panel.columns)


class TestZscoreCandidates(unittest.TestCase):
    def _panel(self, rows):
        panel = pd.DataFrame(rows)
        for c in ALL_CANDIDATES:
            if c not in panel.columns:
                panel[c] = np.nan
        return panel

    def test_zscore_candidates_computes_sector_zscore_per_month(self):
        # Feb has an extra Tech ticker (CCC) so the per-month z-scores differ
        # from Jan's — a cross-month pool (or attaching one month's z to
        # another month's rows) produces different values than +/-1/sqrt(2).
        panel = self._panel([
            {"ticker": "AAA", "month": date(2024, 1, 1), "size": 0.0},
            {"ticker": "BBB", "month": date(2024, 1, 1), "size": 2.0},
            {"ticker": "AAA", "month": date(2024, 2, 1), "size": 0.0},
            {"ticker": "BBB", "month": date(2024, 2, 1), "size": 2.0},
            {"ticker": "CCC", "month": date(2024, 2, 1), "size": 4.0},
        ])

        out = zscore_candidates(panel, {"AAA": "Tech", "BBB": "Tech", "CCC": "Tech"})

        # all 26 candidate z columns are added
        z_cols = [c for c in out.columns if c.endswith("_z")]
        self.assertEqual(z_cols, [c + "_z" for c in ALL_CANDIDATES])

        # Jan: two Tech tickers => z = +/- 1/sqrt(2)
        jan = out[out["month"] == date(2024, 1, 1)].set_index("ticker")
        expected = 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(jan.loc["AAA", "size_z"], -expected, places=12)
        self.assertAlmostEqual(jan.loc["BBB", "size_z"], expected, places=12)

        # Feb: values 0, 2, 4 => mean 2, sample std 2 => z = -1, 0, +1
        feb = out[out["month"] == date(2024, 2, 1)].set_index("ticker")
        self.assertAlmostEqual(feb.loc["AAA", "size_z"], -1.0, places=12)
        self.assertAlmostEqual(feb.loc["BBB", "size_z"], 0.0, places=12)
        self.assertAlmostEqual(feb.loc["CCC", "size_z"], 1.0, places=12)

        # a candidate that is NaN for every ticker stays NaN
        self.assertTrue(out["avg_dollar_volume_z"].isna().all())

    def test_zscore_candidates_single_ticker_sector_stays_nan(self):
        panel = self._panel([
            {"ticker": "AAA", "month": date(2024, 1, 1), "size": 0.0},
            {"ticker": "BBB", "month": date(2024, 1, 1), "size": 2.0},
            {"ticker": "EEE", "month": date(2024, 1, 1), "size": 5.0},
        ])

        out = zscore_candidates(
            panel, {"AAA": "Tech", "BBB": "Tech", "EEE": "Health"}
        )
        by_ticker = out.set_index("ticker")

        self.assertTrue(pd.isna(by_ticker.loc["EEE", "size_z"]))
        self.assertAlmostEqual(by_ticker.loc["AAA", "size_z"], -1.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(by_ticker.loc["BBB", "size_z"], 1.0 / math.sqrt(2.0), places=12)

    def test_zscore_candidates_unknown_sector_groups_missing_tickers(self):
        panel = self._panel([
            {"ticker": "AAA", "month": date(2024, 1, 1), "size": 0.0},
            {"ticker": "BBB", "month": date(2024, 1, 1), "size": 2.0},
            {"ticker": "FFF", "month": date(2024, 1, 1), "size": 7.0},  # not in map
            {"ticker": "GGG", "month": date(2024, 1, 1), "size": 9.0},  # not in map
        ])

        # FFF and GGG are absent from sector_map -> both fall in "Unknown"
        out = zscore_candidates(panel, {"AAA": "Tech", "BBB": "Tech"})
        by_ticker = out.set_index("ticker")

        self.assertAlmostEqual(by_ticker.loc["FFF", "size_z"], -1.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(by_ticker.loc["GGG", "size_z"], 1.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(by_ticker.loc["AAA", "size_z"], -1.0 / math.sqrt(2.0), places=12)


if __name__ == "__main__":
    unittest.main()
