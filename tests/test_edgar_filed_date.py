"""Point-in-time tests: a report must stay invisible until it was filed."""
import sqlite3
import unittest
from datetime import date
from unittest.mock import patch

from src.providers.sec_edgar_provider import SECEdgarProvider
from src.scoring.data_fetch import fetch_latest_fundamentals


def _fact(start, end, val, filed=None):
    fact = {"start": start, "end": end, "val": val}
    if filed is not None:
        fact["filed"] = filed
    return fact


def _company_facts(**concepts):
    return {"facts": {"us-gaap": {tag: {"units": {"USD": facts}} for tag, facts in concepts.items()}}}


def _rows(**concepts):
    provider = SECEdgarProvider(user_agent="test test@example.com")
    with patch.object(SECEdgarProvider, "_fetch_company_facts", return_value=_company_facts(**concepts)), \
            patch("src.providers.sec_edgar_provider.print"):
        return provider.fetch_fundamentals("TEST", "1")


class _SqliteConn:
    """Runs the real query, so ordering and filtering are actually tested."""

    def __init__(self, rows):
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE TABLE fundamentals (ticker, report_date, filed_date, roe, ev_ebitda,"
            " fcf_yield, debt_equity, earnings_variance)"
        )
        self.db.executemany(
            "INSERT INTO fundamentals (ticker, report_date, filed_date, roe) VALUES (?, ?, ?, ?)",
            [(r.ticker, r.report_date.isoformat(), r.filed_date.isoformat(), r.roe) for r in rows],
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return _SqliteCursor(self.db)

    def close(self):
        self.db.close()


class _SqliteCursor:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params):
        self.result = self.db.execute(sql.replace("%s", "?"), [p.isoformat() for p in params])

    def fetchall(self):
        return self.result.fetchall()


class TestFiledDate(unittest.TestCase):
    def test_uses_filing_date_not_period_end(self):
        rows = _rows(NetIncomeLoss=[_fact("2026-01-01", "2026-03-31", 10, "2026-05-01")])
        self.assertEqual(rows[0].report_date, date(2026, 3, 31))
        self.assertEqual(rows[0].filed_date, date(2026, 5, 1))

    def test_later_comparative_does_not_move_the_date(self):
        q1_2025 = ("2025-01-01", "2025-03-31", 10)
        for order in (("2025-05-02", "2026-05-01"), ("2026-05-01", "2025-05-02")):
            with self.subTest(order=order):
                rows = _rows(NetIncomeLoss=[_fact(*q1_2025, filed) for filed in order])
                self.assertEqual(rows[0].filed_date, date(2025, 5, 2))

    def test_missing_or_malformed_filed_is_never_the_period_end(self):
        for filed in (None, "", "not-a-date"):
            with self.subTest(filed=filed):
                rows = _rows(NetIncomeLoss=[_fact("2026-01-01", "2026-03-31", 10, filed)])
                self.assertEqual(rows[0].filed_date, date(2026, 6, 29))

    def test_date_comes_from_the_tag_that_supplied_the_value(self):
        rows = _rows(ProfitLoss=[_fact("2026-01-01", "2026-03-31", 10, "2026-05-01")])
        self.assertEqual(rows[0].filed_date, date(2026, 5, 1))

    def test_equity_only_company_uses_equity_filing_date(self):
        rows = _rows(StockholdersEquity=[_fact(None, "2026-03-31", 10, "2026-05-01")])
        self.assertEqual(rows[0].filed_date, date(2026, 5, 1))


class TestScoringSeesOnlyFiledReports(unittest.TestCase):
    def _latest_report(self, rows, as_of):
        conn = _SqliteConn(rows)
        self.addCleanup(conn.close)
        return fetch_latest_fundamentals(conn, as_of=as_of)["report_date"].tolist()

    def test_quarter_is_hidden_until_filed(self):
        rows = _rows(NetIncomeLoss=[
            _fact("2025-10-01", "2025-12-31", 10, "2026-01-30"),
            _fact("2026-01-01", "2026-03-31", 20, "2026-05-01"),
        ])
        self.assertEqual(self._latest_report(rows, date(2026, 4, 30)), ["2025-12-31"])
        self.assertEqual(self._latest_report(rows, date(2026, 5, 1)), ["2026-03-31"])

    def test_newest_period_wins_when_one_filing_introduces_several(self):
        rows = _rows(NetIncomeLoss=[
            _fact("2025-01-01", "2025-03-31", 10, "2026-05-01"),
            _fact("2026-01-01", "2026-03-31", 20, "2026-05-01"),
        ])
        # Insert newest first, so insertion order cannot hide a missing sort.
        self.assertEqual(self._latest_report(rows[::-1], date(2026, 5, 1)), ["2026-03-31"])


if __name__ == "__main__":
    unittest.main()
