import math
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.scoring import monthly_features
from src.scoring.candidate_features import ALL_CANDIDATES
from src.scoring.monthly_features import (
    CANDIDATE_PRICE_LOOKBACK_DAYS,
    FEATURE_COLUMNS,
    all_nan_feature_columns,
    build_monthly_dataset,
    fetch_candidate_price_history,
    fetch_fundamentals_raw,
    fetch_monthly_features,
    fetch_sector_map,
)

BASE_COLS = ["ticker", "month", "momentum_z", "quality_z", "value_z", "lowvol_z"]
PRICE_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "adj_close"]
FUND_NUMERIC_COLS = [
    "net_income", "equity", "liabilities", "cash", "operating_income",
    "depreciation", "interest_expense", "income_tax", "operating_cash_flow",
    "capex", "eps", "revenue", "shares",
]
FUND_COLS = ["ticker", "report_date"] + FUND_NUMERIC_COLS


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.description = None
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.executed.append((sql, params))
        if "FROM factor_scores" in sql:
            rows, cols = self.conn.base_rows, BASE_COLS
        elif "FROM price_history" in sql:
            rows, cols = self.conn.price_rows, None
        elif "FROM fundamentals_raw" in sql:
            rows, cols = self.conn.fund_rows, None
        elif "FROM universe" in sql:
            rows, cols = self.conn.sector_rows, None
        else:
            raise AssertionError(f"unexpected SQL in fake conn: {sql}")
        self._rows = rows
        self.description = [(c,) for c in cols] if cols else None

    def fetchall(self):
        return self._rows


class _FakeConn:
    """Routes the four queries fetch_monthly_features issues by SQL text, in
    the same cursor/description protocol psycopg2 exposes."""

    def __init__(self, base_rows, price_rows, fund_rows, sector_rows):
        self.base_rows = base_rows
        self.price_rows = price_rows
        self.fund_rows = fund_rows
        self.sector_rows = sector_rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _FakeCursor(self)


def _price_rows():
    """Daily bars for AAA, BBB and SPY across Jan+Feb 2024 (plus Dec 2023 so
    the 20-day windows exist by the Jan snapshot)."""
    dates = pd.bdate_range("2023-12-15", "2024-02-29")
    rows = []
    for ticker, base_close in (("AAA", 100.0), ("BBB", 200.0)):
        for i, d in enumerate(dates):
            close = base_close + (i % 4)
            open_ = close * (1.01 if i % 7 == 0 else 1.0)
            rows.append((
                ticker, d.date(), open_, close * 1.02, close * 0.98,
                close, 1000.0 + (i % 10) * 10, close,
            ))
    for i, d in enumerate(dates):
        close = 400.0 + (i % 3)
        rows.append(("SPY", d.date(), close, close * 1.01, close * 0.99, close, 50000.0, close))
    return rows


def _fund_rows():
    """5 quarterly reports ending 2023-12-31 for AAA and BBB.
    AAA: revenue 100/q, cash 100; BBB: revenue 200/q, cash 300.
    Both: equity 500, liabilities 500 (assets 1000), shares 100, ni 25/q,
    ocf 30/q, capex 10/q, op income 20/q."""
    quarters = [
        date(2022, 12, 31), date(2023, 3, 31), date(2023, 6, 30),
        date(2023, 9, 30), date(2023, 12, 31),
    ]
    rows = []
    for ticker, revenue, cash in (("AAA", 100.0, 100.0), ("BBB", 200.0, 300.0)):
        for rd in quarters:
            rows.append((
                ticker, rd,
                25.0, 500.0, 500.0, cash, 20.0, 1.0, 2.0, 3.0,
                30.0, 10.0, 0.2, revenue, 100.0,
            ))
    return rows


def _base_rows():
    return [
        ("AAA", date(2024, 1, 1), 1.0, 2.0, 3.0, 4.0),
        ("BBB", date(2024, 1, 1), 5.0, 6.0, 7.0, 8.0),
        ("AAA", date(2024, 2, 1), 1.5, 2.5, 3.5, 4.5),
        ("BBB", date(2024, 2, 1), 5.5, 6.5, 7.5, 8.5),
    ]


def _full_conn():
    return _FakeConn(
        base_rows=_base_rows(),
        price_rows=_price_rows(),
        fund_rows=_fund_rows(),
        sector_rows=[("AAA", "Tech"), ("BBB", "Tech"), ("SPY", None)],
    )


class TestFetchMonthlyFeatures(unittest.TestCase):
    def test_fetch_monthly_features_merges_candidate_zs_onto_base_rows(self):
        conn = _full_conn()

        out = fetch_monthly_features(conn, date(2024, 2, 29))

        self.assertEqual(list(out.columns), ["ticker", "month"] + FEATURE_COLUMNS)
        self.assertEqual(len(out), 4)

        # `month` values stay the base frame's datetime.date objects
        self.assertTrue(all(type(m) is date for m in out["month"]))
        self.assertEqual(
            sorted(set(out["month"])), [date(2024, 1, 1), date(2024, 2, 1)]
        )

        # base factor values untouched by the candidate merge
        by_key = out.set_index(["ticker", "month"])
        self.assertAlmostEqual(by_key.loc[("AAA", date(2024, 1, 1)), "momentum_z"], 1.0)
        self.assertAlmostEqual(by_key.loc[("BBB", date(2024, 2, 1)), "lowvol_z"], 8.5)

        # With two tickers per sector, a differing candidate is z = +/-1/sqrt(2).
        expected = 1.0 / math.sqrt(2.0)

        # cash_to_assets: AAA 100/1000=0.1, BBB 300/1000=0.3 -> BBB higher
        for month in (date(2024, 1, 1), date(2024, 2, 1)):
            self.assertAlmostEqual(
                by_key.loc[("AAA", month), "cash_to_assets_z"], -expected, places=9
            )
            self.assertAlmostEqual(
                by_key.loc[("BBB", month), "cash_to_assets_z"], expected, places=9
            )
            # asset_turnover: AAA 400/1000=0.4, BBB 800/1000=0.8 -> BBB higher
            self.assertAlmostEqual(
                by_key.loc[("AAA", month), "asset_turnover_z"], -expected, places=9
            )
            self.assertAlmostEqual(
                by_key.loc[("BBB", month), "asset_turnover_z"], expected, places=9
            )
            # size = log(shares * close); BBB close is ~2x AAA -> BBB higher
            self.assertAlmostEqual(
                by_key.loc[("AAA", month), "size_z"], -expected, places=9
            )
            self.assertAlmostEqual(
                by_key.loc[("BBB", month), "size_z"], expected, places=9
            )
            # operating_margin: AAA 80/400=0.2, BBB 80/800=0.1 -> AAA higher
            self.assertAlmostEqual(
                by_key.loc[("AAA", month), "operating_margin_z"], expected, places=9
            )
            self.assertAlmostEqual(
                by_key.loc[("BBB", month), "operating_margin_z"], -expected, places=9
            )
            # accruals identical (100-120)/1000 for both -> zero dispersion -> 0.0
            self.assertAlmostEqual(by_key.loc[("AAA", month), "accruals_z"], 0.0, places=9)
            self.assertAlmostEqual(by_key.loc[("BBB", month), "accruals_z"], 0.0, places=9)

    def test_fetch_monthly_features_empty_base_returns_without_price_fetch(self):
        conn = _FakeConn(
            base_rows=[],
            price_rows=_price_rows(),
            fund_rows=_fund_rows(),
            sector_rows=[("AAA", "Tech"), ("BBB", "Tech")],
        )

        out = fetch_monthly_features(conn, date(2024, 2, 29))

        self.assertTrue(out.empty)
        self.assertEqual(list(out.columns), BASE_COLS)
        # only the factor_scores query ran — no price/fundamentals/universe fetch
        self.assertEqual(len(conn.executed), 1)
        self.assertIn("FROM factor_scores", conn.executed[0][0])

    def test_fetch_monthly_features_empty_prices_yields_nan_candidate_columns(self):
        conn = _FakeConn(
            base_rows=_base_rows(),
            price_rows=[],
            fund_rows=_fund_rows(),
            sector_rows=[("AAA", "Tech"), ("BBB", "Tech")],
        )

        out = fetch_monthly_features(conn, date(2024, 2, 29))

        self.assertEqual(list(out.columns), ["ticker", "month"] + FEATURE_COLUMNS)
        self.assertEqual(len(out), 4)
        for c in ALL_CANDIDATES:
            self.assertTrue(out[c + "_z"].isna().all(), f"{c}_z should be NaN")
        # base-4 columns still carry their original values
        self.assertAlmostEqual(out["momentum_z"].iloc[0], 1.0)
        self.assertAlmostEqual(out["quality_z"].iloc[1], 6.0)

    def test_month_start_without_current_month_bars_reuses_previous_snapshot(self):
        conn = _FakeConn(
            base_rows=_base_rows(),
            price_rows=[r for r in _price_rows() if r[1] <= date(2024, 1, 31)],
            fund_rows=_fund_rows(),
            sector_rows=[("AAA", "Tech"), ("BBB", "Tech"), ("SPY", None)],
        )

        out = fetch_monthly_features(conn, date(2024, 2, 5))

        self.assertEqual(len(out), 4)
        self.assertEqual(list(out.columns), ["ticker", "month"] + FEATURE_COLUMNS)
        self.assertTrue(all(type(m) is date for m in out["month"]))

        feb = out[out["month"] == date(2024, 2, 1)]
        jan = out[out["month"] == date(2024, 1, 1)]
        candidate_cols = [c + "_z" for c in ALL_CANDIDATES]
        # The fixture is too short for the long-window candidates (sue, the
        # 252-day price features), so those are NaN in BOTH months — the
        # point of this test is that February gets the SAME values January
        # got (the reused snapshot), not NaNs everywhere.
        pd.testing.assert_frame_equal(
            jan.set_index("ticker")[candidate_cols],
            feb.set_index("ticker")[candidate_cols],
        )
        non_null = [c for c in candidate_cols if feb[c].notna().any()]
        self.assertIn("cash_to_assets_z", non_null)
        self.assertIn("size_z", non_null)
        self.assertTrue(feb["cash_to_assets_z"].notna().all())
        self.assertTrue(feb["size_z"].notna().all())

        # February has no bar of its own -> it reuses January's snapshot, so
        # the candidate z-scores are identical for the same tickers.
        feb_by_ticker = feb.set_index("ticker")
        jan_by_ticker = jan.set_index("ticker")
        for ticker in ("AAA", "BBB"):
            self.assertAlmostEqual(
                feb_by_ticker.loc[ticker, "cash_to_assets_z"],
                jan_by_ticker.loc[ticker, "cash_to_assets_z"],
                places=9,
            )
            self.assertAlmostEqual(
                feb_by_ticker.loc[ticker, "size_z"],
                jan_by_ticker.loc[ticker, "size_z"],
                places=9,
            )

        candidate_cols = [c + "_z" for c in ALL_CANDIDATES]
        pd.testing.assert_frame_equal(
            jan[["ticker"] + candidate_cols].reset_index(drop=True),
            feb[["ticker"] + candidate_cols].reset_index(drop=True),
        )

    def test_zscore_cross_section_excludes_tickers_not_in_base(self):
        conn_a = _full_conn()

        dates = pd.bdate_range("2023-12-15", "2024-02-29")
        zzz_price_rows = []
        for i, d in enumerate(dates):
            close = 50.0 + (i % 5)
            zzz_price_rows.append((
                "ZZZ", d.date(), close, close * 1.02, close * 0.98,
                close, 1000.0, close,
            ))
        quarters = [
            date(2022, 12, 31), date(2023, 3, 31), date(2023, 6, 30),
            date(2023, 9, 30), date(2023, 12, 31),
        ]
        zzz_fund_rows = [
            (
                "ZZZ", rd,
                25.0, 500.0, 500.0, 900.0, 20.0, 1.0, 2.0, 3.0,
                30.0, 10.0, 0.2, 900.0, 1000.0,
            )
            for rd in quarters
        ]
        conn_b = _FakeConn(
            base_rows=_base_rows(),
            price_rows=_price_rows() + zzz_price_rows,
            fund_rows=_fund_rows() + zzz_fund_rows,
            sector_rows=[("AAA", "Tech"), ("BBB", "Tech"), ("SPY", None), ("ZZZ", "Tech")],
        )

        out_a = fetch_monthly_features(conn_a, date(2024, 2, 29))
        out_b = fetch_monthly_features(conn_b, date(2024, 2, 29))

        # ZZZ has prices/fundamentals but no factor_scores row — it must not
        # enter the peer group and shift every z-score.
        pd.testing.assert_frame_equal(out_a.reset_index(drop=True), out_b.reset_index(drop=True))

    def test_fetch_monthly_features_queries_price_history_from_800_day_lookback(self):
        conn = _full_conn()
        as_of = date(2024, 2, 29)

        fetch_monthly_features(conn, as_of)

        price_queries = [(sql, params) for sql, params in conn.executed if "FROM price_history" in sql]
        self.assertEqual(len(price_queries), 1)
        params = price_queries[0][1]
        expected_start = date(2024, 1, 1) - timedelta(days=CANDIDATE_PRICE_LOOKBACK_DAYS)
        self.assertEqual(params, (expected_start, as_of))
        self.assertEqual(CANDIDATE_PRICE_LOOKBACK_DAYS, 800)

        fund_queries = [(sql, params) for sql, params in conn.executed if "FROM fundamentals_raw" in sql]
        self.assertEqual(len(fund_queries), 1)
        self.assertEqual(fund_queries[0][1], (as_of,))


class TestCandidateFetchersDecimalCasting(unittest.TestCase):
    def _conn_returning(self, rows):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = rows
        conn.cursor.return_value.__enter__.return_value = cursor
        return conn, cursor

    def test_fetch_candidate_price_history_casts_decimal_to_float(self):
        rows = [
            ("AAA", date(2026, 7, 10), Decimal("100.50"), Decimal("101.00"),
             Decimal("99.00"), Decimal("100.25"), Decimal("12345"), Decimal("100.25")),
        ]
        conn, _ = self._conn_returning(rows)

        df = fetch_candidate_price_history(conn, date(2026, 7, 1), date(2026, 7, 13))

        for col in ("open", "high", "low", "close", "volume", "adj_close"):
            self.assertEqual(df[col].dtype, np.float64, f"{col} should be float64")
            self.assertNotIsInstance(df[col].iloc[0], Decimal)
        self.assertAlmostEqual(df["close"].iloc[0], 100.25)
        self.assertAlmostEqual(df["volume"].iloc[0], 12345.0)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["date"]))

    def test_fetch_fundamentals_raw_casts_decimal_to_float(self):
        rows = [
            tuple(["AAA", date(2025, 12, 31)] + [Decimal(str(i + 1)) for i in range(len(FUND_NUMERIC_COLS))]),
        ]
        conn, cursor = self._conn_returning(rows)

        df = fetch_fundamentals_raw(conn, date(2026, 1, 15))

        self.assertEqual(list(df.columns), FUND_COLS)
        for col in FUND_NUMERIC_COLS:
            self.assertEqual(df[col].dtype, np.float64, f"{col} should be float64")
            self.assertNotIsInstance(df[col].iloc[0], Decimal)
        self.assertAlmostEqual(df["revenue"].iloc[0], 12.0)
        self.assertAlmostEqual(df["shares"].iloc[0], 13.0)
        self.assertEqual(cursor.execute.call_args[0][1], (date(2026, 1, 15),))

    def test_fetch_sector_map_fills_missing_sector_with_unknown(self):
        conn, _ = self._conn_returning([
            ("AAA", "Tech"),
            ("BBB", None),
        ])

        sectors = fetch_sector_map(conn)

        self.assertEqual(sectors, {"AAA": "Tech", "BBB": "Unknown"})


class TestBuildMonthlyDataset(unittest.TestCase):
    def test_build_monthly_dataset_inner_joins_features_and_labels(self):
        def _feature_rows():
            rows = []
            for i, (ticker, month) in enumerate([
                ("AAA", date(2024, 1, 1)),
                ("BBB", date(2024, 1, 1)),
                ("AAA", date(2024, 2, 1)),
                ("CCC", date(2024, 2, 1)),
            ]):
                row = {"ticker": ticker, "month": month}
                for c in FEATURE_COLUMNS:
                    row[c] = i + 1.0
                rows.append(row)
            return pd.DataFrame(rows)

        features = _feature_rows()
        labels = pd.DataFrame({
            "ticker": ["AAA", "BBB", "AAA"],
            "month": [date(2024, 1, 1), date(2024, 1, 1), date(2024, 2, 1)],
            "forward_return_pct": [1.0, 2.0, 3.0],
            "outperform_label": [0, 1, 1],
        })

        with patch.object(monthly_features, "fetch_monthly_features", return_value=features) as mock_feat, \
             patch.object(monthly_features, "fetch_monthly_labels", return_value=labels) as mock_lab:
            merged = build_monthly_dataset(MagicMock(), date(2024, 2, 29), months_back=12)

        mock_feat.assert_called_once()
        mock_lab.assert_called_once()

        # CCC (Feb) has no label -> dropped by the inner join
        self.assertEqual(
            set(zip(merged["ticker"], merged["month"])),
            {("AAA", date(2024, 1, 1)), ("BBB", date(2024, 1, 1)), ("AAA", date(2024, 2, 1))},
        )
        self.assertEqual(len(merged), 3)
        self.assertEqual(list(merged.columns), ["ticker", "month"] + FEATURE_COLUMNS + ["outperform_label"])

        aaa_jan = merged[(merged["ticker"] == "AAA") & (merged["month"] == date(2024, 1, 1))].iloc[0]
        self.assertAlmostEqual(aaa_jan["momentum_z"], 1.0)
        self.assertEqual(aaa_jan["outperform_label"], 0)
        bbb_jan = merged[(merged["ticker"] == "BBB") & (merged["month"] == date(2024, 1, 1))].iloc[0]
        self.assertAlmostEqual(bbb_jan["size_z"], 2.0)
        self.assertEqual(bbb_jan["outperform_label"], 1)


class TestAllNanFeatureColumns(unittest.TestCase):
    def test_lists_columns_that_are_entirely_nan_or_missing(self):
        df = pd.DataFrame({
            "ticker": ["AAA", "BBB"],
            "month": [date(2024, 1, 1), date(2024, 1, 1)],
        })
        for c in FEATURE_COLUMNS:
            df[c] = 1.0
        df["size_z"] = np.nan
        df = df.drop(columns=["sue_z"])

        expected = [c for c in FEATURE_COLUMNS if c in ("sue_z", "size_z")]
        self.assertEqual(all_nan_feature_columns(df), expected)

    def test_returns_empty_list_when_every_feature_has_some_value(self):
        df = pd.DataFrame({
            "ticker": ["AAA", "BBB"],
            "month": [date(2024, 1, 1), date(2024, 1, 1)],
        })
        for c in FEATURE_COLUMNS:
            df[c] = 1.0
        # A single missing value (not a whole-NaN column) must not be flagged.
        df.loc[0, "size_z"] = np.nan

        self.assertEqual(all_nan_feature_columns(df), [])


if __name__ == "__main__":
    unittest.main()
