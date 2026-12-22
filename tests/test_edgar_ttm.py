"""Income and cash flow figures must cover twelve months, and must use only
numbers that were public when the period was first reported."""
import unittest
from unittest.mock import patch

from src.providers.sec_edgar_provider import SECEdgarProvider

LAST_YEAR = ("2024-01-01", "2024-12-31")
LAST_9M = ("2024-01-01", "2024-09-30")
LAST_Q1 = ("2024-01-01", "2024-03-31")
LAST_H1 = ("2024-01-01", "2024-06-30")
Q1 = ("2025-01-01", "2025-03-31")
Q2 = ("2025-04-01", "2025-06-30")
H1 = ("2025-01-01", "2025-06-30")


def _fact(span, val, filed):
    return {"start": span[0], "end": span[1], "val": val, "filed": filed}


def _balance(end, val, filed):
    return {"end": end, "val": val, "filed": filed}


def _rows(**concepts):
    facts = {"facts": {"us-gaap": {tag: {"units": {"USD": f}} for tag, f in concepts.items()}}}
    with patch.object(SECEdgarProvider, "_fetch_company_facts", return_value=facts), \
            patch("src.providers.sec_edgar_provider.print"):
        rows = SECEdgarProvider(user_agent="test test@example.com").fetch_fundamentals("TEST", "1")
    return {row.report_date.isoformat(): row for row in rows}


EQUITY = [_balance("2024-03-31", 1000, "2024-05-01"), _balance("2024-06-30", 1000, "2024-08-01"),
          _balance("2024-12-31", 1000, "2025-02-01"), _balance("2025-03-31", 1000, "2025-05-01"),
          _balance("2025-06-30", 1000, "2025-08-01")]
INCOME = [
    _fact(LAST_Q1, 20, "2024-05-01"), _fact(LAST_H1, 45, "2024-08-01"),
    _fact(LAST_YEAR, 100, "2025-02-01"),
    _fact(Q1, 30, "2025-05-01"),
    _fact(H1, 65, "2025-08-01"), _fact(Q2, 35, "2025-08-01"),
]


class TestTrailingTwelveMonths(unittest.TestCase):
    def test_every_period_covers_a_full_year(self):
        rows = _rows(NetIncomeLoss=INCOME, StockholdersEquity=EQUITY)
        self.assertAlmostEqual(rows["2024-12-31"].roe, 0.100)
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)  # 100 + 30 - 20
        self.assertAlmostEqual(rows["2025-06-30"].roe, 0.120)  # 100 + 65 - 45

    def test_result_does_not_depend_on_fact_order(self):
        rows = _rows(NetIncomeLoss=INCOME[::-1], StockholdersEquity=EQUITY[::-1])
        self.assertAlmostEqual(rows["2025-06-30"].roe, 0.120)

    def test_missing_history_is_null_not_a_partial_year(self):
        rows = _rows(NetIncomeLoss=INCOME, StockholdersEquity=EQUITY)
        self.assertIsNone(rows["2024-03-31"].roe)
        no_prior = [f for f in INCOME if (f["start"], f["end"]) != LAST_Q1]
        self.assertIsNone(_rows(NetIncomeLoss=no_prior, StockholdersEquity=EQUITY)["2025-03-31"].roe)

    def test_52_and_53_week_years(self):
        rows = _rows(
            NetIncomeLoss=[
                _fact(("2023-10-01", "2023-12-30"), 20, "2024-02-01"),  # 13 weeks
                _fact(("2023-10-01", "2024-10-05"), 100, "2024-11-01"),  # 53 weeks
                _fact(("2024-10-06", "2025-01-11"), 30, "2025-02-01"),  # 14 weeks
            ],
            StockholdersEquity=[_balance("2025-01-11", 1000, "2025-02-01")],
        )
        self.assertAlmostEqual(rows["2025-01-11"].roe, 0.110)

    def test_sparse_first_tag_does_not_hide_the_second(self):
        rows = _rows(NetIncomeLoss=[_fact(LAST_YEAR, 100, "2025-02-01")], ProfitLoss=INCOME, StockholdersEquity=EQUITY)
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)

    def test_equity_tag_can_change_between_periods(self):
        rows = _rows(
            NetIncomeLoss=INCOME,
            StockholdersEquity=[_balance("2025-06-30", 1000, "2025-08-01")],
            StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=EQUITY[:4],
        )
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)
        self.assertAlmostEqual(rows["2025-06-30"].roe, 0.120)

    def test_old_value_is_not_reused_for_years(self):
        later = _fact(("2026-01-01", "2026-12-31"), 200, "2027-02-01")
        rows = _rows(NetIncomeLoss=INCOME + [later], StockholdersEquity=EQUITY)
        self.assertIsNone(rows["2026-12-31"].roe)


class TestRestatementsDoNotLeakBack(unittest.TestCase):
    def test_row_keeps_the_figures_first_reported(self):
        restated = INCOME + [_fact(LAST_YEAR, 500, "2026-02-01"), _fact(Q1, 300, "2026-05-01")]
        rows = _rows(NetIncomeLoss=restated, StockholdersEquity=EQUITY + [_balance("2025-03-31", 5, "2026-05-01")])
        self.assertAlmostEqual(rows["2024-12-31"].roe, 0.100)
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)

    def test_restated_part_is_not_subtracted_from_an_unrestated_year(self):
        # The Q1 2025 filing restates Q1 2024, but not the full year.
        rows = _rows(NetIncomeLoss=INCOME + [_fact(LAST_Q1, 90, "2025-05-01")], StockholdersEquity=EQUITY)
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)

    def test_balance_sheet_value_filed_later_is_not_used(self):
        late = [_balance("2024-12-31", 1000, "2025-02-01"), _balance("2025-03-31", 500, "2026-05-01")]
        rows = _rows(NetIncomeLoss=INCOME, StockholdersEquity=late)
        self.assertAlmostEqual(rows["2025-03-31"].roe, 0.110)


class TestEarningsVariance(unittest.TestCase):
    def test_fourth_quarter_is_derived_not_the_full_year(self):
        eps = [
            _fact(LAST_Q1, 1.0, "2024-05-01"),
            _fact(("2024-04-01", "2024-06-30"), 1.0, "2024-08-01"), _fact(LAST_H1, 2.0, "2024-08-01"),
            _fact(("2024-07-01", "2024-09-30"), 1.0, "2024-11-01"), _fact(LAST_9M, 3.0, "2024-11-01"),
            _fact(LAST_YEAR, 4.0, "2025-02-01"),
        ]
        rows = _rows(EarningsPerShareDiluted=eps, NetIncomeLoss=INCOME, StockholdersEquity=EQUITY)
        # Four equal quarters: perfectly stable earnings.
        self.assertAlmostEqual(rows["2024-12-31"].earnings_variance, 0.0)


if __name__ == "__main__":
    unittest.main()
