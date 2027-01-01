import unittest
from datetime import date, datetime, timedelta, timezone

from src.trading_session import latest_completed_session


def utc(year, month, day, hour, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


class TestLatestCompletedSession(unittest.TestCase):
    def test_run_on_time_uses_the_session_that_just_closed(self):
        self.assertEqual(latest_completed_session(utc(2026, 7, 16, 21, 50)), date(2026, 7, 16))

    def test_run_delayed_past_utc_midnight_keeps_the_same_session(self):
        # Real start time of a run scheduled for Thursday 2026-07-16 21:50 UTC.
        self.assertEqual(latest_completed_session(utc(2026, 7, 17, 6, 25)), date(2026, 7, 16))

    def test_friday_run_delayed_into_saturday_is_still_friday(self):
        self.assertEqual(latest_completed_session(utc(2026, 7, 18, 5, 52)), date(2026, 7, 17))

    def test_weekend_and_monday_morning_belong_to_friday(self):
        for now in (utc(2026, 7, 18, 21), utc(2026, 7, 19, 12), utc(2026, 7, 20, 13)):
            with self.subTest(now=now):
                self.assertEqual(latest_completed_session(now), date(2026, 7, 17))

    def test_session_changes_at_the_4pm_new_york_close_all_year(self):
        # 4pm in New York is 20:00 UTC in summer and 21:00 UTC in winter.
        for close in (utc(2026, 7, 16, 20), utc(2026, 12, 17, 21)):
            with self.subTest(close=close):
                self.assertEqual(latest_completed_session(close), close.date())
                self.assertEqual(
                    latest_completed_session(close - timedelta(minutes=1)),
                    close.date() - timedelta(days=1),
                )

    def test_same_moment_gives_same_session_in_any_timezone(self):
        now = utc(2026, 7, 17, 0, 30)
        tokyo = now.astimezone(timezone(timedelta(hours=9)))
        self.assertEqual(latest_completed_session(tokyo), latest_completed_session(now))

    def test_naive_datetime_is_rejected(self):
        with self.assertRaises(ValueError):
            latest_completed_session(datetime(2026, 7, 16, 21, 50))


if __name__ == "__main__":
    unittest.main()
