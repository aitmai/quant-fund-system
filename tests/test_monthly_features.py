import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.scoring import monthly_features


def _fake_conn(rows=None, description=None):
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = rows if rows is not None else []
    cursor.description = description
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn, cursor


def _fake_multi_query_conn(query_results):
    """Returns a mocked connection whose cursor yields successive (rows, description)
    tuples on each execute/fetchall call (features query first, labels query second)."""
    conn = MagicMock()
    cursor = MagicMock()
    side_effects = [rows for rows, _ in query_results]
    descriptions = [desc for _, desc in query_results]
    cursor.fetchall.side_effect = side_effects

    def _on_execute(*_args, **_kwargs):
        if descriptions:
            cursor.description = descriptions.pop(0)

    cursor.execute.side_effect = _on_execute
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn, cursor


class TestLabelMaturityCalendarDays(unittest.TestCase):
    def test_default_21_trading_days_is_35_calendar_days(self):
        self.assertEqual(monthly_features.DEFAULT_HORIZON_TRADING_DAYS, 21)
        self.assertEqual(monthly_features.label_maturity_calendar_days(21), 35)

    def test_scales_with_horizon_and_rejects_non_positive(self):
        self.assertEqual(monthly_features.label_maturity_calendar_days(1), 6)
        self.assertEqual(monthly_features.label_maturity_calendar_days(5), 11)
        self.assertEqual(monthly_features.label_maturity_calendar_days(63), 96)
        with self.assertRaises(ValueError):
            monthly_features.label_maturity_calendar_days(0)
        with self.assertRaises(ValueError):
            monthly_features.label_maturity_calendar_days(-5)


class TestFetchMonthlyFeatures(unittest.TestCase):
    def test_query_deduplicates_per_ticker_score_date_and_respects_as_of(self):
        conn, cursor = _fake_conn(rows=[])
        as_of = date(2026, 7, 15)

        df = monthly_features.fetch_monthly_features(conn, as_of, months_back=36)

        sql, params = cursor.execute.call_args[0]
        self.assertIn("ROW_NUMBER() OVER", sql)
        self.assertIn("PARTITION BY fs.ticker, fs.score_date", sql)
        self.assertIn("LEFT JOIN job_runs", sql)
        self.assertIn("WHERE rn = 1", sql)
        self.assertIn("fs.score_date <= %s", sql)
        self.assertIn("make_interval(months => %s)", sql)
        self.assertEqual(params, [as_of, as_of, 36])
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), ["ticker", "month", *monthly_features.FEATURE_COLUMNS])

    def test_decimal_values_cast_to_float_and_missing_preserved_as_nan(self):
        rows = [
            ("AAPL", date(2026, 6, 1), Decimal("1.25"), Decimal("0.50"), None, Decimal("-0.75")),
        ]
        conn, _ = _fake_conn(rows=rows)

        df = monthly_features.fetch_monthly_features(conn, date(2026, 7, 15))

        for col in monthly_features.FEATURE_COLUMNS:
            self.assertEqual(df[col].dtype, np.float64)
        self.assertAlmostEqual(df["momentum_z"].iloc[0], 1.25)
        self.assertAlmostEqual(df["quality_z"].iloc[0], 0.50)
        self.assertTrue(np.isnan(df["value_z"].iloc[0]))
        self.assertAlmostEqual(df["lowvol_z"].iloc[0], -0.75)

    def test_months_back_none_omits_lower_bound_filter(self):
        conn, cursor = _fake_conn(rows=[])
        as_of = date(2026, 7, 15)

        monthly_features.fetch_monthly_features(conn, as_of, months_back=None)

        sql, params = cursor.execute.call_args[0]
        self.assertNotIn("make_interval", sql)
        self.assertEqual(params, [as_of])


class TestFetchMonthlyLabels(unittest.TestCase):
    def test_query_filters_default_horizon_and_maturity_cutoff(self):
        conn, cursor = _fake_conn(rows=[])
        as_of = date(2026, 7, 15)
        expected_cutoff = as_of - timedelta(days=35)

        df = monthly_features.fetch_monthly_labels(conn, as_of, months_back=36)

        sql, params = cursor.execute.call_args[0]
        self.assertIn("horizon_trading_days = %s", sql)
        self.assertIn("score_date <= %s", sql)
        self.assertIn("make_interval(months => %s)", sql)
        self.assertEqual(params, [21, expected_cutoff, as_of, 36])
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), ["ticker", "month", "forward_return_pct", "outperform_label"])

    def test_custom_horizon_and_maturity_override(self):
        conn, cursor = _fake_conn(rows=[])
        as_of = date(2026, 7, 15)

        monthly_features.fetch_monthly_labels(
            conn, as_of, horizon_trading_days=5, maturity_calendar_days=10
        )

        _, params = cursor.execute.call_args[0]
        self.assertEqual(params, [5, date(2026, 7, 5)])

    def test_invalid_maturity_raises_value_error(self):
        conn, _ = _fake_conn(rows=[])
        with self.assertRaises(ValueError):
            monthly_features.fetch_monthly_labels(conn, date(2026, 7, 15), maturity_calendar_days=-1)
        with self.assertRaises(ValueError):
            monthly_features.fetch_monthly_labels(conn, date(2026, 7, 15), horizon_trading_days=0)

    def test_defensive_cutoff_drops_immature_months_nan_returns_and_null_months(self):
        as_of = date(2026, 7, 15)  # cutoff = 2026-06-10
        rows = [
            ("T0", date(2026, 5, 1), Decimal("1.0")),
            ("T1", date(2026, 5, 1), Decimal("10.0")),
            ("T2", date(2026, 5, 1), None),  # missing return must be excluded, not labeled 0
            ("T0", date(2026, 6, 1), Decimal("2.0")),  # mature: month 2026-06-01 <= 2026-06-10
            ("T3", None, Decimal("3.0")),             # null month must be dropped safely
            ("T4", pd.NaT, Decimal("4.0")),           # NaT month must be dropped safely
            # Immature month (> 2026-06-10) must be filtered out defensively
            ("T0", date(2026, 7, 1), Decimal("50.0")),
        ]
        conn, _ = _fake_conn(rows=rows)

        df = monthly_features.fetch_monthly_labels(conn, as_of)

        self.assertEqual(df["forward_return_pct"].dtype, np.float64)
        self.assertEqual(set(df["month"]), {date(2026, 5, 1), date(2026, 6, 1)})
        may_rows = df[df["month"] == date(2026, 5, 1)]
        self.assertEqual(set(may_rows["ticker"]), {"T0", "T1"})
        self.assertEqual(int(may_rows.loc[may_rows["ticker"] == "T1", "outperform_label"].iloc[0]), 1)
        self.assertEqual(int(may_rows.loc[may_rows["ticker"] == "T0", "outperform_label"].iloc[0]), 0)

    def test_cutoff_boundary_drops_month_when_first_of_month_exceeds_cutoff(self):
        # For as_of = 2026-07-03, cutoff = 2026-05-29, so June (2026-06-01) is excluded
        as_of = date(2026, 7, 3)
        rows = [
            ("T0", date(2026, 5, 1), Decimal("2.0")),
            ("T0", date(2026, 6, 1), Decimal("5.0")),
        ]
        conn, _ = _fake_conn(rows=rows)

        df = monthly_features.fetch_monthly_labels(conn, as_of)

        self.assertEqual(list(df["month"]), [date(2026, 5, 1)])

    def test_all_nan_returns_produce_empty_dataframe_with_label_column(self):
        conn, _ = _fake_conn(rows=[("T0", date(2026, 5, 1), None)])
        df = monthly_features.fetch_monthly_labels(conn, date(2026, 7, 15))
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), ["ticker", "month", "forward_return_pct", "outperform_label"])

    def test_cross_sectional_top_decile_computed_within_each_month(self):
        as_of = date(2026, 8, 15)
        rows = []
        for month in (date(2026, 5, 1), date(2026, 6, 1)):
            for i in range(10):
                # Month 6 has lower absolute returns than Month 5, yet its top
                # ticker must still get outperform_label=1 (cross-sectional rank).
                base = 20.0 if month.month == 5 else -10.0
                rows.append((f"T{i}", month, Decimal(str(base + i))))
        conn, _ = _fake_conn(rows=rows)

        df = monthly_features.fetch_monthly_labels(conn, as_of)

        for month in (date(2026, 5, 1), date(2026, 6, 1)):
            sub = df[df["month"] == month]
            winners = sub[sub["outperform_label"] == 1]["ticker"].tolist()
            # With 10 items, percentile ranks are 0.1..1.0; >= 0.90 selects T8 (0.9) and T9 (1.0).
            self.assertEqual(winners, ["T8", "T9"])
            self.assertEqual(int(sub["outperform_label"].sum()), 2)


class TestBuildMonthlyDataset(unittest.TestCase):
    def test_drops_recent_unmatured_months_and_trains_downstream_pipeline(self):
        as_of = date(2026, 7, 15)  # label cutoff = 2026-06-10
        feature_rows = []
        label_rows = []
        for month in (date(2026, 5, 1), date(2026, 6, 1)):
            for i in range(10):
                feature_rows.append(
                    (
                        f"T{i}",
                        month,
                        Decimal(str(i * 0.2)),
                        Decimal(str((i % 3) * 0.1)),
                        None if i == 0 else Decimal("0.05"),
                        Decimal(str(-i * 0.05)),
                    )
                )
                label_rows.append((f"T{i}", month, Decimal(str(i - 3))))

        # Add July features (no mature label yet as of 2026-07-15)
        feature_rows.append(
            ("T9", date(2026, 7, 1), Decimal("2.0"), Decimal("1.0"), Decimal("0.5"), Decimal("0.5"))
        )
        # Even if July somehow existed in labels, defensive cutoff drops it
        label_rows.append(("T9", date(2026, 7, 1), Decimal("99.0")))

        conn, cursor = _fake_multi_query_conn([(feature_rows, None), (label_rows, None)])

        dataset = monthly_features.build_monthly_dataset(conn, as_of, months_back=36)

        self.assertEqual(cursor.execute.call_count, 2)
        self.assertNotIn(date(2026, 7, 1), set(dataset["month"]))
        self.assertEqual(len(dataset), 20)
        self.assertEqual(
            list(dataset.columns),
            ["ticker", "month", *monthly_features.FEATURE_COLUMNS, "outperform_label"],
        )

        # Compatibility check with train_ml_ranking_model.py's exact sklearn Pipeline
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ])
        pipeline.fit(dataset[monthly_features.FEATURE_COLUMNS], dataset["outperform_label"])
        probs = pipeline.predict_proba(dataset[monthly_features.FEATURE_COLUMNS])[:, 1]
        self.assertEqual(len(probs), 20)
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_empty_labels_returns_empty_dataset_with_expected_schema(self):
        feature_rows = [
            ("T0", date(2026, 7, 1), Decimal("1.0"), Decimal("0.5"), Decimal("0.2"), Decimal("-0.1")),
        ]
        conn, _ = _fake_multi_query_conn([(feature_rows, None), ([], None)])

        dataset = monthly_features.build_monthly_dataset(conn, date(2026, 7, 15), months_back=36)

        self.assertTrue(dataset.empty)
        self.assertEqual(
            list(dataset.columns),
            ["ticker", "month", *monthly_features.FEATURE_COLUMNS, "outperform_label"],
        )


if __name__ == "__main__":
    unittest.main()
