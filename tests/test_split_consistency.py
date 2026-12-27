"""
Market cap must not depend on splits, on which price provider answered, or
on anything published later. All fixtures are made up, except the NVDA
figures: share counts are from its SEC filings, prices are the closes of
2023-10-27 and 2024-01-26.
"""

import unittest
from contextlib import redirect_stderr
from datetime import date, datetime, timedelta
from io import StringIO
from unittest.mock import MagicMock, patch

import pandas as pd

from src.ingestion import fundamentals_ingestion, price_ingestion
from src.providers import provider_factory
from src.providers.price_provider_base import PriceBar, PriceProviderError, PricesNotReadyError, share_split_ratio
from src.providers.sec_edgar_provider import SECEdgarProvider
from src.providers.share_counts import ShareCount, first_filed_dates, select_share_count, shares_on_price_basis
from src.providers.tiingo_provider import TiingoProvider
from src.providers.yfinance_provider import YFinanceProvider

NAN = float("nan")

# One made-up stock with a 4-for-1 split on Thursday 2024-03-07, as each
# provider reports it. (date, close, dividend-adjusted close, volume, split)
YAHOO_ROWS = [
    ("2024-03-05", 100.0, 99.0, 4000, 0.0),
    ("2024-03-06", 101.0, 99.99, 4400, 0.0),
    ("2024-03-07", 102.0, 100.98, 4800, 4.0),
    ("2024-03-08", 103.0, 101.97, 5200, 0.0),
]
TIINGO_ROWS = [
    ("2024-03-05", 400.0, 99.0, 1000, 1.0),
    ("2024-03-06", 404.0, 99.99, 1100, 1.0),
    ("2024-03-07", 102.0, 100.98, 4800, 4.0),
    ("2024-03-08", 103.0, 101.97, 5200, 1.0),
]


def yahoo_bars(rows, end=date(2024, 3, 8)):
    frame = pd.DataFrame(
        [{"Open": c, "High": c, "Low": c, "Close": c, "Adj Close": a, "Volume": v, "Stock Splits": s}
         for _, c, a, v, s in rows],
        index=pd.DatetimeIndex([r[0] for r in rows], tz="America/New_York"),
    )
    with patch("src.providers.yfinance_provider.yf.Ticker") as ticker:
        ticker.return_value.history.return_value = frame
        bars = YFinanceProvider().fetch_history("TEST", date(2024, 3, 5), end)
        # Undoing Yahoo's adjustment needs every split up to today.
        kwargs = ticker.return_value.history.call_args.kwargs
        assert kwargs["end"] > date.today().isoformat()
        assert kwargs["actions"]  # without it there is no "Stock Splits" column
        return bars


def tiingo_bars(rows):
    response = MagicMock(status_code=200)
    response.json.return_value = [
        {"date": f"{d}T00:00:00.000Z", "open": c, "high": c, "low": c, "close": c,
         "adjClose": a, "volume": v, "splitFactor": s, "divCash": 0.0}
        for d, c, a, v, s in rows
    ]
    with patch("src.providers.tiingo_provider.requests.get", return_value=response):
        return TiingoProvider(api_key="test").fetch_history("TEST", date(2024, 3, 5), date(2024, 3, 8))


def fundamentals(report_date, share_versions, closes, splits=(), published="2024-02-21", tag="dei"):
    """The real provider, on a company with $100 of free cash flow in the
    year to report_date. share_versions: [(as_of, shares, filed)]"""
    year_start = (date.fromisoformat(report_date) - timedelta(days=364)).isoformat()

    def flow(value):
        return {"units": {"USD": [{"start": year_start, "end": report_date, "val": value, "filed": published}]}}

    shares = {"units": {"shares": [{"end": e, "val": v, "filed": f} for e, v, f in share_versions]}}
    facts = {"us-gaap": {"NetIncomeLoss": flow(50), "NetCashProvidedByUsedInOperatingActivities": flow(100)}, "dei": {}}
    if tag == "dei":
        facts["dei"]["EntityCommonStockSharesOutstanding"] = shares
    else:
        facts["us-gaap"]["CommonStockSharesOutstanding"] = shares

    cursor = MagicMock()
    cursor.fetchall.side_effect = [closes, list(splits)]
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    with patch.object(SECEdgarProvider, "_fetch_company_facts", return_value={"facts": facts}):
        with redirect_stderr(StringIO()):  # "liabilities missing" etc.
            return SECEdgarProvider(user_agent="test").fetch_fundamentals("TEST", "1", conn=conn)[-1]


def market_cap(*args, **kwargs):
    fcf_yield = fundamentals(*args, **kwargs).fcf_yield
    return None if fcf_yield is None else 100 / fcf_yield


def market_cap_from_bars(bars, report_date, share_versions, published):
    return market_cap(
        report_date, share_versions,
        [(b.date, b.close) for b in bars],
        [(b.date, b.split_ratio) for b in bars if b.split_ratio],
        published=published,
    )


class TestShareSplitRatio(unittest.TestCase):
    def test_real_splits(self):
        for reported, expected in [(10.0, 10), (1.5, 1.5), (50.0, 50), (0.2, 0.2), (0.333333, 1 / 3), (0.125, 0.125), (1.998, 2)]:
            self.assertAlmostEqual(share_split_ratio(reported), expected)

    def test_spinoffs_and_days_without_a_split(self):
        # GE, FedEx, DuPont, Honeywell: spin-offs the feeds report as splits.
        for reported in [1.253, 1.241, 2.39, 0.9535, 1.0, 0.0, None, float("nan"), float("inf")]:
            self.assertIsNone(share_split_ratio(reported))


class TestProvidersAgree(unittest.TestCase):
    def test_yahoo_is_converted_to_as_traded(self):
        bars = yahoo_bars(YAHOO_ROWS)
        self.assertEqual([b.close for b in bars], [400.0, 404.0, 102.0, 103.0])
        self.assertEqual([b.open for b in bars], [400.0, 404.0, 102.0, 103.0])
        self.assertEqual([b.volume for b in bars], [1000, 1100, 4800, 5200])

    def test_tiingo_is_already_as_traded(self):
        bars = tiingo_bars(TIINGO_ROWS)
        self.assertEqual([b.close for b in bars], [400.0, 404.0, 102.0, 103.0])
        self.assertEqual([b.split_ratio for b in bars], [None, None, 4.0, None])

    def test_both_providers_return_the_same_bars(self):
        self.assertEqual(yahoo_bars(YAHOO_ROWS), tiingo_bars(TIINGO_ROWS))

    def test_adj_close_is_left_alone(self):
        # Momentum, low volatility and labels are computed from it.
        self.assertEqual([b.adj_close for b in yahoo_bars(YAHOO_ROWS)], [r[2] for r in YAHOO_ROWS])

    def test_reverse_split(self):
        bars = yahoo_bars([("2024-03-06", 50.0, 50.0, 200, 0.0), ("2024-03-07", 51.0, 51.0, 210, 0.2)])
        self.assertEqual([b.close for b in bars], [10.0, 51.0])
        self.assertEqual([b.volume for b in bars], [1000, 210])

    def test_two_splits_compound(self):
        bars = yahoo_bars([
            ("2024-03-05", 10.0, 10.0, 600, 0.0), ("2024-03-06", 10.0, 10.0, 600, 2.0), ("2024-03-07", 10.0, 10.0, 600, 3.0),
        ])
        self.assertEqual([b.close for b in bars], [60.0, 30.0, 10.0])

    def test_spinoff_changes_the_price_but_is_not_a_split(self):
        # Yahoo adjusts the older prices and volume for a spin-off as well.
        bars = yahoo_bars([("2024-03-06", 100.0, 100.0, 1253, 0.0), ("2024-03-07", 100.0, 100.0, 500, 1.253)])
        self.assertEqual([b.close for b in bars], [125.3, 100.0])
        self.assertEqual([b.volume for b in bars], [1000, 500])
        self.assertEqual([b.split_ratio for b in bars], [None, None])

    def test_a_split_after_end_date_is_still_undone(self):
        bars = yahoo_bars(YAHOO_ROWS, end=date(2024, 3, 6))
        self.assertEqual([(b.date.day, b.close) for b in bars], [(5, 400.0), (6, 404.0)])

    def test_yahoo_split_listed_before_prices_are_adjusted_is_refused(self):
        unadjusted = [("2024-03-06", 404.0, 404.0, 1100, 0.0), ("2024-03-07", 102.0, 102.0, 4800, 4.0)]
        with self.assertRaises(PriceProviderError) as ctx:
            yahoo_bars(unadjusted)
        self.assertTrue(ctx.exception.retryable)

    def test_yahoo_split_listed_before_that_day_has_a_price_is_refused(self):
        # yfinance then adds a row without prices. The older prices can't be
        # adjusted yet, so undoing the split would make them 4 times too big.
        for ratio in (4.0, 1.253):  # also for a spin-off
            with self.subTest(ratio=ratio), self.assertRaises(PricesNotReadyError):
                yahoo_bars([("2024-03-06", 404.0, 404.0, 1100, 0.0), ("2024-03-07", NAN, NAN, NAN, ratio)])

    def test_yahoo_split_on_a_day_without_a_price_is_still_checked(self):
        gap = [("2024-03-07", NAN, NAN, NAN, 4.0), ("2024-03-08", 102.0, 102.0, 4800, 0.0)]
        with self.assertRaises(PricesNotReadyError):
            yahoo_bars([("2024-03-06", 404.0, 404.0, 1100, 0.0)] + gap)
        bars = yahoo_bars([("2024-03-06", 101.0, 101.0, 4400, 0.0)] + gap)
        self.assertEqual(bars[0].close, 404.0)
        self.assertEqual([b.split_ratio for b in bars], [None, 4.0, None])  # kept, so that it is stored

    def test_yahoo_small_ratio_is_doubted_only_while_it_is_new(self):
        # Down 20% on the day of a 3-for-2 split. Is it adjusted? Can't tell.
        def rows(event_day):
            before, day = event_day - timedelta(days=1), event_day
            return [(before.isoformat(), 100.0, 100.0, 10, 0.0), (day.isoformat(), 80.0, 80.0, 10, 1.5)]

        with self.assertRaises(PricesNotReadyError):
            yahoo_bars(rows(date.today()), end=date.today())
        self.assertEqual(yahoo_bars(rows(date(2024, 3, 7)))[0].close, 150.0)

    def test_yahoo_dividend_listed_before_that_day_has_a_price_is_dropped(self):
        bars = yahoo_bars(YAHOO_ROWS[:2] + [("2024-03-07", NAN, NAN, NAN, 0.0)])
        self.assertEqual([b.date.day for b in bars], [5, 6])

    def test_yahoo_without_a_split_column_is_an_error(self):
        frame = pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2024-03-05"]))
        with patch("src.providers.yfinance_provider.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = frame
            with self.assertRaises(PriceProviderError):
                YFinanceProvider().fetch_history("TEST", date(2024, 3, 5))

    def test_not_ready_does_not_count_against_yahoo(self):
        yahoo, tiingo = MagicMock(), MagicMock()
        yahoo.return_value.fetch_history.side_effect = PricesNotReadyError("split not applied yet")
        # Tiingo's own failures trip its breaker, Yahoo's waiting must not.
        tiingo.return_value.fetch_history.side_effect = PriceProviderError("no data", retryable=False)
        provider_factory.reset_circuit_breaker()
        self.addCleanup(provider_factory.reset_circuit_breaker)
        with patch.object(provider_factory, "get_active_provider_name", return_value="yfinance"), \
                patch.dict(provider_factory.PROVIDER_CLASSES, {"tiingo": tiingo, "yfinance": yahoo}), \
                redirect_stderr(StringIO()):
            for _ in range(provider_factory.PROVIDER_FAILURE_CIRCUIT_THRESHOLD + 2):
                # Not Tiingo's error: the ticker must wait, not use up a retry.
                with self.assertRaises(PricesNotReadyError):
                    provider_factory.fetch_with_fallback(MagicMock(), "TEST", date(2024, 3, 5))
        self.assertEqual(provider_factory._rate_limited_providers, {"tiingo"})
        self.assertEqual(provider_factory._consecutive_failures["yfinance"], 0)

    def test_fallback_to_yahoo_returns_the_same_prices(self):
        tiingo, yahoo = MagicMock(), MagicMock()
        tiingo.return_value.fetch_history.side_effect = PriceProviderError("rate limit", retryable=True)
        yahoo.return_value.fetch_history.return_value = yahoo_bars(YAHOO_ROWS)
        with patch.object(provider_factory, "get_active_provider_name", return_value="tiingo"), \
                patch.dict(provider_factory.PROVIDER_CLASSES, {"tiingo": tiingo, "yfinance": yahoo}), \
                redirect_stderr(StringIO()):
            bars, used = provider_factory.fetch_with_fallback(MagicMock(), "TEST", date(2024, 3, 5), date(2024, 3, 8))
        self.assertEqual(used, "yfinance")
        self.assertEqual(bars, tiingo_bars(TIINGO_ROWS))


class TestShareCountSelection(unittest.TestCase):
    ORIGINAL = ShareCount("2024-01-28", 2.464e9, "2024-02-21")
    RESTATED = ShareCount("2024-01-28", 24.643e9, "2025-02-26")

    def test_ignores_versions_published_later(self):
        for versions in ([self.ORIGINAL, self.RESTATED], [self.RESTATED, self.ORIGINAL]):
            self.assertEqual(select_share_count([versions], "2024-01-28", "2024-02-21"), self.ORIGINAL)

    def test_uses_a_correction_that_was_already_public(self):
        self.assertEqual(
            select_share_count([[self.ORIGINAL, self.RESTATED]], "2024-01-28", "2025-03-01"), self.RESTATED)

    def test_nothing_public_yet(self):
        self.assertIsNone(select_share_count([[self.RESTATED]], "2024-01-28", "2024-02-21"))

    def test_an_unpublished_exact_match_does_not_hide_a_public_cover_page_count(self):
        cover_page = ShareCount("2024-02-16", 2.5e9, "2024-02-21")
        self.assertEqual(
            select_share_count([[self.RESTATED], [cover_page]], "2024-01-28", "2024-02-21"), cover_page)

    def test_preferred_source_wins_on_the_same_date(self):
        other = ShareCount("2024-01-28", 9.9e9, "2024-02-21")
        self.assertEqual(select_share_count([[self.ORIGINAL], [other]], "2024-01-28", "2024-02-21"), self.ORIGINAL)

    def test_a_count_off_by_a_thousand_is_skipped(self):
        earlier = [ShareCount(d, 59_400_000, d) for d in ("2024-03-31", "2024-06-30", "2024-09-30")]
        for wrong in (59_388, 59_388_000_000):
            slip = ShareCount("2024-12-31", wrong, "2025-02-25")
            cover_page = ShareCount("2025-01-31", 59_390_000, "2025-02-25")
            self.assertEqual(
                select_share_count([earlier + [slip], [cover_page]], "2024-12-31", "2025-02-25"), cover_page)
            self.assertIsNone(select_share_count([earlier + [slip]], "2024-12-31", "2025-02-25"))

    def test_placeholder_counts_do_not_make_the_real_one_look_wrong(self):
        # SKYD: a shell company with 1,000 shares until it listed.
        shell = [ShareCount(d, 1000, d) for d in ("2024-12-31", "2025-03-31", "2025-06-30")]
        real = ShareCount("2025-11-07", 1_071_666_977, "2025-11-10")
        self.assertEqual(select_share_count([shell, [real]], "2025-09-30", "2025-11-10"), real)

    def test_publication_date_is_the_earliest_under_any_tag(self):
        def tag(*entries):
            return {"units": {"USD": [{"end": e, "filed": f, "val": 1} for e, f in entries]}}

        facts = {"NetIncomeLoss": tag(("2024-01-28", "2025-02-26"), ("2024-01-28", "2024-02-21")),
                 "ProfitLoss": tag(("2024-01-28", "2024-02-28"), ("2023-10-29", "2023-11-21"))}
        self.assertEqual(first_filed_dates(facts, ("NetIncomeLoss", "ProfitLoss")),
                         {"2024-01-28": "2024-02-21", "2023-10-29": "2023-11-21"})

    def test_too_far_away(self):
        self.assertIsNone(select_share_count([[self.ORIGINAL]], "2024-04-28", None))

    def test_split_is_applied_only_between_the_two_dates(self):
        count = ShareCount("2024-05-24", 100.0, "2024-05-29")
        split = [("2024-06-10", 10.0)]
        self.assertEqual(shares_on_price_basis(count, "2024-04-26", split), 100.0)  # price and count both before
        self.assertEqual(shares_on_price_basis(count, "2024-06-07", split), 100.0)
        self.assertEqual(shares_on_price_basis(count, "2024-06-10", split), 1000.0)  # price already after
        later = ShareCount("2024-05-24", 1000.0, "2024-06-12")
        self.assertEqual(shares_on_price_basis(later, "2024-04-26", split), 100.0)  # count already after
        self.assertEqual(shares_on_price_basis(later, "2024-06-10", split), 1000.0)


class TestStoredPrices(unittest.TestCase):
    """A close of None stands for a row stored before migration 007."""

    SHARES = [("2023-12-31", 1000, "2024-02-21")]

    def _cap(self, closes):
        return market_cap("2023-12-31", self.SHARES, closes)

    def test_nothing_is_returned_if_a_period_depends_on_an_old_price(self):
        with self.assertRaises(PricesNotReadyError):
            self._cap([(date(2023, 12, 29), None)])
        with self.assertRaises(PricesNotReadyError):  # too long ago to stand in
            self._cap([(date(2023, 12, 1), 50.0), (date(2023, 12, 29), None)])

    def test_one_old_day_among_new_ones_uses_the_close_before_it(self):
        self.assertAlmostEqual(self._cap([(date(2023, 12, 28), 50.0), (date(2023, 12, 29), None)]), 50_000)

    def test_old_prices_that_no_period_needs_are_fine(self):
        closes = [(date(2023, 6, 1), None), (date(2023, 12, 29), 50.0), (date(2024, 1, 2), None)]
        self.assertAlmostEqual(self._cap(closes), 50_000)


class TestMarketCap(unittest.TestCase):
    # 1,000 shares at $404 before the 4-for-1 split.
    REPORT, FILED_BEFORE, FILED_AFTER = "2024-03-06", "2024-03-06", "2024-03-20"

    def test_same_for_both_providers_whether_or_not_the_filing_includes_the_split(self):
        for bars in (yahoo_bars(YAHOO_ROWS), tiingo_bars(TIINGO_ROWS)):
            for shares, filed in ((1000, self.FILED_BEFORE), (4000, self.FILED_AFTER)):
                with self.subTest(shares=shares, provider_close=bars[0].close):
                    cap = market_cap_from_bars(bars, self.REPORT, [(self.REPORT, shares, filed)], published=filed)
                    self.assertAlmostEqual(cap, 404_000)

    def test_price_after_the_split_with_a_count_from_before_it(self):
        cap = market_cap_from_bars(
            yahoo_bars(YAHOO_ROWS), "2024-03-08", [("2024-03-01", 1000, "2024-03-04")], published="2024-03-20")
        self.assertAlmostEqual(cap, 103.0 * 4000)

    def test_reverse_split(self):
        bars = yahoo_bars([("2024-03-06", 50.0, 50.0, 200, 0.0), ("2024-03-07", 51.0, 51.0, 210, 0.2)])
        for shares, filed in ((1000, self.FILED_BEFORE), (200, self.FILED_AFTER)):
            cap = market_cap_from_bars(bars, self.REPORT, [(self.REPORT, shares, filed)], published=filed)
            self.assertAlmostEqual(cap, 10_000)

    def test_spinoff_does_not_change_the_share_count(self):
        bars = yahoo_bars([("2024-03-06", 100.0, 100.0, 500, 0.0), ("2024-03-07", 100.0, 100.0, 500, 1.253)])
        cap = market_cap_from_bars(bars, self.REPORT, [(self.REPORT, 1000, "2024-03-20")], published="2024-03-20")
        self.assertAlmostEqual(cap, 125_300)

    def test_dividends_do_not_change_it(self):
        paid = [(d, c, a / 2, v, s) for d, c, a, v, s in YAHOO_ROWS]
        shares = [(self.REPORT, 1000, self.FILED_BEFORE)]
        self.assertEqual(
            market_cap_from_bars(yahoo_bars(paid), self.REPORT, shares, self.FILED_BEFORE),
            market_cap_from_bars(yahoo_bars(YAHOO_ROWS), self.REPORT, shares, self.FILED_BEFORE))

    def test_filed_on_the_day_of_the_split(self):
        bars = yahoo_bars(YAHOO_ROWS)
        cap = market_cap_from_bars(bars, self.REPORT, [(self.REPORT, 4000, "2024-03-07")], published="2024-03-07")
        self.assertAlmostEqual(cap, 404_000)

    def test_the_price_date_decides_not_the_report_date(self):
        # The period ends on the day of the split, but the last price is from
        # the Friday before it.
        cap = market_cap("2024-03-11", [("2024-03-11", 4000, "2024-03-20")],
                         [(date(2024, 3, 8), 400.0)], [(date(2024, 3, 11), 4)],
                         published="2024-03-20")
        self.assertAlmostEqual(cap, 400_000)

    def test_no_split(self):
        self.assertAlmostEqual(
            market_cap("2023-12-31", [("2023-12-31", 1000, "2024-02-21")], [(date(2023, 12, 29), 50.0)]), 50_000)

    def test_a_later_filing_never_changes_a_past_row(self):
        closes = [(date(2024, 1, 26), 610.31)]
        original = ("2024-01-28", 2_464_000_000, "2024-02-21")
        restated = ("2024-01-28", 24_643_000_000, "2025-02-26")
        split = [(date(2024, 6, 10), 10)]
        before = fundamentals("2024-01-28", [original], closes, tag="us-gaap")
        after = fundamentals("2024-01-28", [original, restated], closes, split, tag="us-gaap")
        self.assertEqual(vars(before), vars(after))


class TestNvidiaRegression(unittest.TestCase):
    """10-for-1 split on 2024-06-10. Before the fix, the October 2023 quarter
    came out at $100bn with Yahoo prices, and the January 2024 one at $15tn
    with Tiingo prices."""

    SPLIT = [(date(2024, 6, 10), 10)]

    def _check(self, report_date, price_day, yahoo_close, share_versions, published, expected, tag="dei"):
        bars = yahoo_bars(
            [(price_day, yahoo_close, yahoo_close, 10, 0.0), ("2024-06-07", 120.888, 120.888, 10, 0.0),
             ("2024-06-10", 121.79, 121.79, 10, 10.0)], end=date(2024, 6, 10))
        cap = market_cap(report_date, share_versions, [(b.date, b.close) for b in bars], self.SPLIT,
                         published=published, tag=tag)
        self.assertAlmostEqual(cap / 1e9, expected, places=0)

    def test_october_2023(self):
        self._check("2023-10-29", "2023-10-27", 40.50, [("2023-11-17", 2_470_000_000, "2023-11-21")],
                    "2023-11-21", 1000.35)

    def test_january_2024_which_was_restated_a_year_later(self):
        self._check("2024-01-28", "2024-01-26", 61.031,
                    [("2024-01-28", 2_464_000_000, "2024-02-21"), ("2024-01-28", 24_643_000_000, "2025-02-26")],
                    "2024-02-21", 1503.8, tag="us-gaap")


class TestIngestion(unittest.TestCase):
    TODAY = date.today()
    LAST_FETCHED = TODAY - timedelta(days=2)

    def _run(self, fetch_result, last_fetched=LAST_FETCHED, last_closed=TODAY - timedelta(days=1)):
        """Runs price ingestion for one ticker and returns the mocks."""
        mocks = {name: MagicMock() for name in (
            "seed_new_tickers", "budget", "mark_success", "mark_failure", "mark_waiting",
            "upsert_price_bars", "upsert_splits")}
        mocks["budget"].remaining_ticker_budget.return_value = (5, "")
        fetch = MagicMock(side_effect=[fetch_result])
        with patch.multiple(
            price_ingestion, REQUEST_DELAY_SECONDS=0, fetch_with_fallback=fetch,
            get_candidates=MagicMock(return_value=[("TEST", last_fetched, 0)]),
            last_closed_day=MagicMock(return_value=last_closed), **mocks,
        ), redirect_stderr(StringIO()):
            self.summary = price_ingestion.run(MagicMock())
        return MagicMock(fetch=fetch, **mocks)

    def _bar(self, days_ago, close, split_ratio=None):
        return PriceBar(
            "TEST", self.TODAY - timedelta(days=days_ago), close, close, close, close, close, 100, split_ratio)

    def test_looks_back_for_a_missed_split_without_rewriting_older_prices(self):
        missed_split, new = self._bar(2, 10, split_ratio=4.0), self._bar(1, 11)
        mocks = self._run(([missed_split, new], "tiingo"))
        self.assertEqual(mocks.upsert_price_bars.call_args.args[1], [new])
        self.assertEqual(mocks.upsert_splits.call_args.args[1], [missed_split, new])
        self.assertLess(mocks.fetch.call_args.args[2], self.LAST_FETCHED)
        # Not today, whose bar would then never be asked for.
        self.assertEqual(mocks.mark_success.call_args.args[2], new.date)

    def test_no_new_day_is_not_a_success(self):
        # Success would move last_fetched_date past a day that is never asked
        # for again. The look-back means the response is hardly ever empty.
        for bars in ([self._bar(2, 10)], [self._bar(2, 10), self._bar(1, None)], []):
            with self.subTest(bars=bars):
                self._assert_waits(self._run((bars, "tiingo")))

    def test_a_live_price_is_not_stored_as_the_close(self):
        mocks = self._run(([self._bar(1, 11), self._bar(0, 12)], "tiingo"))
        self.assertEqual([b.close for b in mocks.upsert_price_bars.call_args.args[1]], [11])
        self.assertEqual(mocks.mark_success.call_args.args[2], self.TODAY - timedelta(days=1))

    def test_no_request_when_no_session_has_closed_since(self):
        mocks = self._run(([], "tiingo"), last_closed=self.LAST_FETCHED)
        mocks.fetch.assert_not_called()
        self.assertEqual(mocks.mark_success.call_args.args[2], self.LAST_FETCHED)

    def test_prices_that_stopped_are_a_failure(self):
        # Delisted. The look-back keeps returning the last days it traded.
        last = self.TODAY - timedelta(days=20)
        mocks = self._run(([self._bar(20, 10)], "yfinance"), last_fetched=last)
        mocks.mark_failure.assert_called_once()
        mocks.mark_waiting.assert_not_called()

    def test_last_closed_day(self):
        friday, monday = date(2024, 6, 7), date(2024, 6, 10)
        for now, expected in [
            (datetime(2024, 6, 10, 12, 0), friday), (datetime(2024, 6, 10, 16, 14), friday),
            (datetime(2024, 6, 10, 16, 15), monday), (datetime(2024, 6, 11, 9, 0), monday),
            (datetime(2024, 6, 8, 20, 0), friday), (datetime(2024, 6, 9, 20, 0), friday),
        ]:
            with self.subTest(now=now):
                self.assertEqual(price_ingestion.last_closed_day(now), expected)

    def test_waiting_for_a_split_to_be_applied_does_not_use_up_a_retry(self):
        self._assert_waits(self._run(PricesNotReadyError("split not applied yet")))

    def _assert_waits(self, mocks):
        mocks.mark_waiting.assert_called_once()
        mocks.mark_success.assert_not_called()
        mocks.mark_failure.assert_not_called()
        mocks.upsert_price_bars.assert_not_called()
        self.assertEqual((self.summary["waiting"], self.summary["failed"]), (1, 0))

    def test_fundamentals_wait_without_writing_anything(self):
        provider = MagicMock()
        provider.return_value.fetch_fundamentals.side_effect = PricesNotReadyError("old prices")
        mocks = {name: MagicMock() for name in (
            "seed_new_tickers", "budget", "mark_success", "mark_failure", "mark_waiting", "upsert_fundamentals_rows")}
        mocks["budget"].remaining_ticker_budget.return_value = (5, "")
        with patch.multiple(
            fundamentals_ingestion, REQUEST_DELAY_SECONDS=0, SECEdgarProvider=provider,
            get_candidates=MagicMock(return_value=[("TEST", 0, "1")]), **mocks,
        ), redirect_stderr(StringIO()):
            summary = fundamentals_ingestion.run(MagicMock())
        self.assertEqual((summary["waiting_for_prices"], summary["succeeded"], summary["failed"]), (1, 0, 0))
        mocks["mark_waiting"].assert_called_once()
        for name in ("mark_success", "mark_failure", "upsert_fundamentals_rows"):
            mocks[name].assert_not_called()


if __name__ == "__main__":
    unittest.main()
