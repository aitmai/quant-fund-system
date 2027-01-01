"""SEC accession boundaries and class-specific inputs."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from src.providers.sec_edgar_provider import SECEdgarProvider, _original_reports


def tagged(entries, unit="USD"):
    return {"units": {unit: entries}}


def fact(value, period="2024-03-31", filed="2024-04-25", accn="original", **kw):
    return dict(val=value, filed=filed, accn=accn, end=period, form="10-Q", **kw)


class TestOriginalFilings(unittest.TestCase):
    def setUp(self):
        self.provider = SECEdgarProvider(user_agent="unittest")
        self.db = MagicMock()
        self.db.cursor.return_value.__enter__.return_value.fetchall.return_value = [(date(2024, 3, 28), 10)]
        self.gaap = {
            "NetIncomeLoss": tagged([fact(50, start="2023-10-01"), fact(10, start="2024-01-01")]),
            "StockholdersEquity": tagged([fact(100)]),
            "Liabilities": tagged([fact(50)]),
            "NetCashProvidedByUsedInOperatingActivities": tagged([fact(20)]),
        }
        self.payload = {"facts": {"us-gaap": self.gaap}}

    def fetch(self, classes=None):
        with patch.object(self.provider, "_fetch_company_facts", return_value=self.payload):
            return self.provider.fetch_fundamentals("ABC", "0", conn=self.db, class_facts=classes)

    def test_later_restatement_cannot_rewrite_original_ratios(self):
        first = self.fetch()[0]
        self.gaap["NetIncomeLoss"]["units"]["USD"].extend([
            fact(900, filed="2024-08-01", accn="q2"),
            fact(999, filed="2024-08-01", accn="q2", period="2024-06-30"),
            fact(70, filed="bad"), fact(100, filed="2024-03-01"),
        ])
        self.gaap["StockholdersEquity"]["units"]["USD"].append(fact(500, filed="2024-08-01", accn="q2"))
        self.gaap["CommonStockSharesOutstanding"] = tagged([fact(1000, filed="2024-08-01", accn="q2")], "shares")
        old, new = self.fetch()
        self.assertEqual(vars(first), vars(old))
        self.assertEqual(old.roe, .1)
        self.assertEqual(old.filed_date, date(2024, 4, 25))
        self.assertIsNone(new.roe)
        self.assertIsNone(old.fcf_yield)

    def test_share_inputs_must_match_the_same_filing(self):
        period = date(2024, 3, 31)
        before = self.fetch({(period, date(2024, 4, 26)): (200, 1)})[0]
        self.assertIsNone(before.fcf_yield)
        original = self.fetch({(period, date(2024, 4, 25)): (200, 1)})[0]
        self.assertEqual(original.fcf_yield, .01)
        self.payload["facts"]["dei"] = {"EntityCommonStockSharesOutstanding": tagged([
            fact(100, period="2024-04-15"), fact(800, period="2024-05-15")], "shares")}
        self.assertEqual(self.fetch()[0].fcf_yield, .02)

    def test_sparse_shares_fall_back_by_period(self):
        self.gaap["CommonStockSharesOutstanding"] = tagged([fact(5, period="2023-12-31")], "shares")
        self.gaap["WeightedAverageNumberOfDilutedSharesOutstanding"] = tagged([fact(40)], "shares")
        self.assertEqual(self.fetch()[0].fcf_yield, .05)
        self.assertEqual(_original_reports({"facts": {}})[1], {})
