import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock

from src.scoring import monthly_features


def _weekdays(start, end):
    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


class FakeLabelsDb:
    """Minimal stand-in for Postgres: answers the trading-calendar query
    from a list of dates and the training_labels query from a list of
    (ticker, score_date, horizon, forward_return_pct) rows, applying the
    same WHERE filters the real SQL applies. Lets the tests check the
    rows that survive, not just the SQL text."""

    def __init__(self, trading_days, label_rows):
        self.trading_days = trading_days
        self.label_rows = label_rows
        self.executed = []
        self.conn = MagicMock()
        self.conn.cursor.side_effect = self._new_cursor

    def _new_cursor(self):
        db = self
        cursor = MagicMock()
        state = {}

        def execute(query, params):
            db.executed.append((query, list(params)))
            if "FROM price_history" in query:
                as_of, lower, limit = params
                days = [d for d in db.trading_days if lower <= d <= as_of]
                state["rows"] = [(d,) for d in sorted(days, reverse=True)[:limit]]
                state["cols"] = ["date"]
            else:
                as_of, cutoff, horizon = params[:3]
                grouped = {}
                for ticker, score_date, h, ret in db.label_rows:
                    if score_date <= as_of and score_date < cutoff and h == horizon:
                        key = (ticker, score_date.replace(day=1))
                        grouped.setdefault(key, []).append(ret)
                state["rows"] = [(t, m, sum(v) / len(v)) for (t, m), v in grouped.items()]
                state["cols"] = ["ticker", "month", "forward_return_pct"]
            cursor.description = [(c,) for c in state["cols"]]

        cursor.execute.side_effect = execute
        cursor.fetchall.side_effect = lambda: state["rows"]
        ctx = MagicMock()
        ctx.__enter__.return_value = cursor
        ctx.__exit__.return_value = False
        return ctx


class TestLabelCutoffDate(unittest.TestCase):
    def test_cutoff_is_horizon_trading_days_back_from_as_of(self):
        days = _weekdays(date(2026, 3, 2), date(2026, 3, 31))  # 22 weekdays
        cutoff = monthly_features.label_cutoff_date(days, horizon=21)
        # 21 trading days back from Mar 31 lands on Mar 3: a label scored
        # on Mar 2 starts Mar 2 and ends exactly on Mar 31, so it is known.
        self.assertEqual(cutoff, date(2026, 3, 3))

    def test_label_on_the_cutoff_would_end_after_as_of(self):
        days = _weekdays(date(2026, 3, 2), date(2026, 3, 31))
        cutoff = monthly_features.label_cutoff_date(days, horizon=21)
        start_idx = days.index(cutoff)
        # Its window ends one trading day past the last known day.
        self.assertEqual(start_idx + 21, len(days))

    def test_not_enough_history_means_no_label_is_known(self):
        days = _weekdays(date(2026, 3, 2), date(2026, 3, 6))
        self.assertEqual(monthly_features.label_cutoff_date(days, horizon=21), date.min)

    def test_rejects_non_positive_horizon(self):
        with self.assertRaises(ValueError):
            monthly_features.label_cutoff_date([date(2026, 3, 2)], horizon=0)


class TestFetchMonthlyLabelsPointInTime(unittest.TestCase):
    def setUp(self):
        self.trading_days = _weekdays(date(2026, 1, 1), date(2026, 6, 30))

    def test_labels_still_open_on_as_of_date_are_excluded(self):
        # Training "as of" Mar 31. The table was filled later (June), so it
        # already holds labels for March score dates whose 21-day windows
        # end in April — the model must not see those.
        rows = [
            ("AAA", date(2026, 2, 27), 21, 5.0),   # ends ~Mar 30: known
            ("AAA", date(2026, 3, 20), 21, 40.0),  # ends mid-April: not known yet
            ("BBB", date(2026, 3, 20), 21, -30.0),
        ]
        db = FakeLabelsDb(self.trading_days, rows)

        df = monthly_features.fetch_monthly_labels(db.conn, date(2026, 3, 31), horizon=21)

        self.assertEqual(df["month"].tolist(), [date(2026, 2, 1)])
        self.assertEqual(df["forward_return_pct"].tolist(), [5.0])

    def test_only_the_requested_horizon_is_read(self):
        rows = [
            ("AAA", date(2026, 1, 5), 21, 2.0),
            ("AAA", date(2026, 1, 5), 63, 50.0),  # different horizon, must not be averaged in
        ]
        db = FakeLabelsDb(self.trading_days, rows)

        df = monthly_features.fetch_monthly_labels(db.conn, date(2026, 3, 31), horizon=21)

        self.assertEqual(df["forward_return_pct"].tolist(), [2.0])

    def test_as_of_today_keeps_every_concluded_label(self):
        rows = [("AAA", date(2026, 5, 4), 21, 3.0), ("BBB", date(2026, 5, 4), 21, 1.0)]
        db = FakeLabelsDb(self.trading_days, rows)

        df = monthly_features.fetch_monthly_labels(db.conn, date(2026, 6, 30), horizon=21)

        self.assertEqual(sorted(df["ticker"].tolist()), ["AAA", "BBB"])

    def test_months_back_still_applied_after_new_filters(self):
        db = FakeLabelsDb(self.trading_days, [])

        monthly_features.fetch_monthly_labels(db.conn, date(2026, 6, 30), months_back=36, horizon=21)

        query, params = db.executed[-1]
        self.assertIn("make_interval", query)
        self.assertEqual(params[3:], [date(2026, 6, 30), 36])


if __name__ == "__main__":
    unittest.main()
