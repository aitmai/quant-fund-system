import unittest
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pandas as pd

from src.scoring import monthly_features

WEEKLY_COLUMNS = [
    "ticker", "score_date", "momentum_z", "quality_z", "value_z", "lowvol_z", "run_id", "run_started_at",
]


def _started(day, hour=21):
    # job_runs.start_time is TIMESTAMPTZ — psycopg2 hands back aware datetimes.
    return datetime(2026, 3, day, hour, 0, tzinfo=timezone.utc)


def _row(ticker, score_date, momentum_z, run_id, run_started_at, quality_z="0.0", value_z="0.0", lowvol_z="0.0"):
    # Decimal / None, not float / NaN — the shape psycopg2 actually
    # returns for NUMERIC columns, which is what the production code has
    # to cope with.
    def numeric(value):
        return None if value is None else Decimal(str(value))
    return (
        ticker, score_date, numeric(momentum_z), numeric(quality_z), numeric(value_z), numeric(lowvol_z),
        run_id, run_started_at,
    )


def _weekly(rows):
    return pd.DataFrame(rows, columns=WEEKLY_COLUMNS)


def _fake_conn(rows):
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = rows
    cursor.description = [(name,) for name in WEEKLY_COLUMNS]
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn, cursor


class TestLatestRunPerScoreDate(unittest.TestCase):
    def test_rerun_of_a_score_date_replaces_the_earlier_run(self):
        # 2026-03-02 was scored, then scored again the next morning after
        # a data fix. Only the second run's value may survive.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "factor_scoring-zzzz", _started(2)),
            _row("AAA", date(2026, 3, 2), 3.0, "factor_scoring-aaaa", _started(3, hour=9)),
        ])

        result = monthly_features.latest_run_per_score_date(weekly)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["run_id"], "factor_scoring-aaaa")
        self.assertEqual(result.iloc[0]["momentum_z"], Decimal("3.0"))

    def test_latest_is_by_run_start_time_not_by_run_id_order(self):
        # run_id is f"{stage}-{uuid4().hex[:10]}" — its sort order says
        # nothing about which run came later. Here the alphabetically
        # LAST run_id is the OLDER run.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 9.0, "factor_scoring-ffffffffff", _started(2)),
            _row("AAA", date(2026, 3, 2), 1.0, "factor_scoring-0000000000", _started(5)),
        ])

        result = monthly_features.latest_run_per_score_date(weekly)

        self.assertEqual(result.iloc[0]["run_id"], "factor_scoring-0000000000")

    def test_each_ticker_and_date_is_resolved_on_its_own(self):
        # The re-run only covered AAA. BBB's single row from the first
        # run must stay — "latest run" is per (ticker, score_date), not
        # one winning run_id for the whole date.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-old", _started(2)),
            _row("BBB", date(2026, 3, 2), 2.0, "run-old", _started(2)),
            _row("AAA", date(2026, 3, 2), 5.0, "run-new", _started(3)),
            _row("AAA", date(2026, 3, 9), 4.0, "run-next-week", _started(9)),
        ])

        result = monthly_features.latest_run_per_score_date(weekly)

        kept = {(r.ticker, r.score_date): r.run_id for r in result.itertuples(index=False)}
        self.assertEqual(kept, {
            ("AAA", date(2026, 3, 2)): "run-new",
            ("BBB", date(2026, 3, 2)): "run-old",
            ("AAA", date(2026, 3, 9)): "run-next-week",
        })

    def test_row_with_no_job_run_loses_to_one_that_has_a_start_time(self):
        # run_factor_scoring.run() called without a JobRun writes rows
        # whose run_id has no job_runs entry, so no start time. Unknown
        # age must not beat a run we can actually date — whichever order
        # the rows arrive in.
        logged = _row("AAA", date(2026, 3, 2), 2.0, "factor_scoring-abc", _started(2))
        unlogged = _row("AAA", date(2026, 3, 2), 7.0, "factor_scoring-manual-2026-03-02", None)

        for rows in ([logged, unlogged], [unlogged, logged]):
            result = monthly_features.latest_run_per_score_date(_weekly(rows))
            self.assertEqual(result["run_id"].tolist(), ["factor_scoring-abc"])

    def test_row_with_no_job_run_is_kept_when_it_is_the_only_one(self):
        weekly = _weekly([_row("AAA", date(2026, 3, 2), 7.0, "factor_scoring-manual-2026-03-02", None)])

        result = monthly_features.latest_run_per_score_date(weekly)

        self.assertEqual(len(result), 1)

    def test_tie_is_broken_the_same_way_whatever_order_the_rows_arrive_in(self):
        first = _row("AAA", date(2026, 3, 2), 1.0, "run-a", _started(2))
        second = _row("AAA", date(2026, 3, 2), 2.0, "run-b", _started(2))

        picks = {
            monthly_features.latest_run_per_score_date(_weekly(rows)).iloc[0]["run_id"]
            for rows in ([first, second], [second, first])
        }

        self.assertEqual(picks, {"run-b"})

    def test_empty_input_comes_back_empty(self):
        self.assertTrue(monthly_features.latest_run_per_score_date(_weekly([])).empty)


class TestMonthlyFeaturesFromWeekly(unittest.TestCase):
    def test_score_date_run_three_times_counts_once_in_the_monthly_mean(self):
        # Two March score dates. The first was run three times (1.0, 1.0,
        # then a corrected 3.0); the second once (5.0).
        #   every row averaged (old behaviour): (1 + 1 + 3 + 5) / 4 = 2.5
        #   each date once, latest run:         (3 + 5) / 2         = 4.0
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2)),
            _row("AAA", date(2026, 3, 2), 1.0, "run-2", _started(3)),
            _row("AAA", date(2026, 3, 2), 3.0, "run-3", _started(4)),
            _row("AAA", date(2026, 3, 9), 5.0, "run-4", _started(9)),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["month"], date(2026, 3, 1))
        self.assertAlmostEqual(result.iloc[0]["momentum_z"], 4.0)

    def test_dates_scored_once_give_the_plain_mean(self):
        # No re-runs anywhere: the result is the ordinary monthly mean,
        # i.e. unchanged from before for a table with no duplicates.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2), quality_z=0.5),
            _row("AAA", date(2026, 3, 9), 2.0, "run-2", _started(9), quality_z=1.5),
            _row("AAA", date(2026, 3, 16), 6.0, "run-3", _started(16), quality_z=-2.0),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly).iloc[0]

        self.assertAlmostEqual(result["momentum_z"], 3.0)
        self.assertAlmostEqual(result["quality_z"], 0.0)

    def test_one_row_per_ticker_month_in_month_then_ticker_order(self):
        weekly = _weekly([
            _row("BBB", date(2026, 3, 2), 1.0, "run-1", _started(2)),
            _row("AAA", date(2026, 3, 2), 2.0, "run-1", _started(2)),
            _row("AAA", date(2026, 2, 23), 3.0, "run-0", datetime(2026, 2, 23, 21, tzinfo=timezone.utc)),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly)

        self.assertEqual(
            list(zip(result["month"], result["ticker"])),
            [(date(2026, 2, 1), "AAA"), (date(2026, 3, 1), "AAA"), (date(2026, 3, 1), "BBB")],
        )
        self.assertEqual(result.columns.tolist(), ["ticker", "month"] + monthly_features.FEATURE_COLUMNS)

    def test_null_zscore_is_left_out_of_the_mean_not_counted_as_zero(self):
        # value_z is NULL on one of two dates. The monthly value is the
        # other date's 2.0 — not (0 + 2) / 2 = 1.0.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2), value_z=None),
            _row("AAA", date(2026, 3, 9), 1.0, "run-2", _started(9), value_z=2.0),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly)

        self.assertAlmostEqual(result.iloc[0]["value_z"], 2.0)

    def test_factor_missing_all_month_is_nan_not_zero(self):
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2), quality_z=None),
            _row("AAA", date(2026, 3, 9), 1.0, "run-2", _started(9), quality_z=None),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly)

        self.assertTrue(pd.isna(result.iloc[0]["quality_z"]))

    def test_null_in_the_latest_run_is_not_backfilled_from_an_older_run(self):
        # The re-run found no fundamentals for AAA (quality NULL) where
        # the first run had a value. The latest run is the truth as last
        # computed; reaching back for the older number would be exactly
        # the stale-value mix this function exists to prevent.
        weekly = _weekly([
            _row("AAA", date(2026, 3, 2), 1.0, "run-old", _started(2), quality_z=1.8),
            _row("AAA", date(2026, 3, 2), 1.0, "run-new", _started(3), quality_z=None),
        ])

        result = monthly_features.monthly_features_from_weekly(weekly)

        self.assertTrue(pd.isna(result.iloc[0]["quality_z"]))

    def test_features_come_back_as_floats(self):
        weekly = _weekly([_row("AAA", date(2026, 3, 2), 1.25, "run-1", _started(2))])

        result = monthly_features.monthly_features_from_weekly(weekly)

        for column in monthly_features.FEATURE_COLUMNS:
            self.assertEqual(result[column].dtype, float)

    def test_no_rows_gives_an_empty_frame_with_the_expected_columns(self):
        result = monthly_features.monthly_features_from_weekly(_weekly([]))

        self.assertTrue(result.empty)
        self.assertEqual(result.columns.tolist(), ["ticker", "month"] + monthly_features.FEATURE_COLUMNS)


class TestFetchMonthlyFeatures(unittest.TestCase):
    def test_query_brings_each_rows_run_start_time_and_keeps_unlogged_runs(self):
        conn, cursor = _fake_conn([])

        monthly_features.fetch_monthly_features(conn, date(2026, 3, 31), months_back=36)

        sql = " ".join(cursor.execute.call_args[0][0].split())
        self.assertIn("LEFT JOIN job_runs jr ON jr.run_id = fs.run_id", sql)
        self.assertIn("jr.start_time AS run_started_at", sql)
        self.assertEqual(cursor.execute.call_args[0][1], [date(2026, 3, 31), date(2026, 3, 31), 36])

    def test_no_window_means_no_lower_date_bound(self):
        conn, cursor = _fake_conn([])

        monthly_features.fetch_monthly_features(conn, date(2026, 3, 31))

        self.assertNotIn("make_interval", cursor.execute.call_args[0][0])
        self.assertEqual(cursor.execute.call_args[0][1], [date(2026, 3, 31)])

    @patch("builtins.print")
    def test_superseded_rows_are_dropped_and_reported(self, mock_print):
        conn, cursor = _fake_conn([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2)),
            _row("AAA", date(2026, 3, 2), 3.0, "run-2", _started(3)),
            _row("AAA", date(2026, 3, 9), 5.0, "run-3", _started(9)),
        ])

        result = monthly_features.fetch_monthly_features(conn, date(2026, 3, 31))

        self.assertAlmostEqual(result.iloc[0]["momentum_z"], 4.0)
        printed = " ".join(str(call.args[0]) for call in mock_print.call_args_list)
        self.assertIn("1 of 3 factor_scores rows", printed)

    @patch("builtins.print")
    def test_nothing_is_printed_when_no_date_was_rerun(self, mock_print):
        conn, cursor = _fake_conn([
            _row("AAA", date(2026, 3, 2), 1.0, "run-1", _started(2)),
            _row("AAA", date(2026, 3, 9), 5.0, "run-2", _started(9)),
        ])

        monthly_features.fetch_monthly_features(conn, date(2026, 3, 31))

        mock_print.assert_not_called()

    def test_no_rows_gives_an_empty_frame_callers_can_still_index(self):
        # run_ml_ranking_cron.py checks `.empty` and train reads
        # FEATURE_COLUMNS — both must work on the empty result.
        conn, cursor = _fake_conn([])

        result = monthly_features.fetch_monthly_features(conn, date(2026, 3, 31))

        self.assertTrue(result.empty)
        self.assertEqual(result[monthly_features.FEATURE_COLUMNS].shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
