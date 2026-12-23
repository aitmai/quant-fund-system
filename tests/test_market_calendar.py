import unittest
from datetime import date, datetime, timedelta, timezone

from src import market_calendar


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class TestHolidays(unittest.TestCase):
    def _closures(self, year):
        day, closures = date(year, 1, 1), []
        while day.year == year:
            if day.weekday() < 5 and not market_calendar.is_trading_day(day):
                closures.append((day.month, day.day))
            day += timedelta(days=1)
        return closures

    def test_matches_published_nyse_calendar(self):
        # NYSE Group's published 2026 and 2027 full-day closures. 2027 covers
        # both kinds of observed holiday (Saturday -> Friday, Sunday -> Monday).
        self.assertEqual(self._closures(2026), [
            (1, 1), (1, 19), (2, 16), (4, 3), (5, 25), (6, 19), (7, 3), (9, 7), (11, 26), (12, 25)])
        self.assertEqual(self._closures(2027), [
            (1, 1), (1, 18), (2, 15), (3, 26), (5, 31), (6, 18), (7, 5), (9, 6), (11, 25), (12, 24)])

    def test_special_closure_is_not_a_trading_day(self):
        self.assertFalse(market_calendar.is_trading_day(date(2025, 1, 9)))

    def test_saturday_new_year_does_not_close_the_friday_before(self):
        self.assertTrue(market_calendar.is_trading_day(date(2021, 12, 31)))


class TestLastCompletedSession(unittest.TestCase):
    def test_depends_on_new_york_time_not_the_utc_date(self):
        cases = [
            ("before the open", _utc(2026, 12, 2, 12, 0), date(2026, 12, 1)),
            ("while trading", _utc(2026, 12, 2, 18, 0), date(2026, 12, 1)),
            ("closed, not settled", _utc(2026, 12, 2, 21, 30), date(2026, 12, 1)),
            ("settled", _utc(2026, 12, 2, 23, 0), date(2026, 12, 2)),
            ("evening, already tomorrow in UTC", _utc(2026, 12, 3, 4, 0), date(2026, 12, 2)),
            ("weekend", _utc(2026, 12, 5, 15, 0), date(2026, 12, 4)),
            ("Thanksgiving evening", _utc(2026, 11, 27, 1, 0), date(2026, 11, 25)),
            ("settled in daylight saving time", _utc(2026, 7, 1, 22, 0), date(2026, 7, 1)),
        ]
        for name, now, expected in cases:
            with self.subTest(name):
                self.assertEqual(market_calendar.last_completed_session(now), expected)


class TestSessionRanges(unittest.TestCase):
    def test_trading_days_is_inclusive_and_skips_closures(self):
        days = market_calendar.trading_days(date(2026, 11, 25), date(2026, 11, 30))
        self.assertEqual(days, [date(2026, 11, 25), date(2026, 11, 27), date(2026, 11, 30)])

    def test_sessions_ending_counts_back_from_a_non_trading_day(self):
        days = market_calendar.sessions_ending(date(2026, 11, 29), 2)
        self.assertEqual(days, [date(2026, 11, 25), date(2026, 11, 27)])


if __name__ == "__main__":
    unittest.main()
