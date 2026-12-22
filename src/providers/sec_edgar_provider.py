"""
SEC EDGAR fundamentals provider (DESIGN.md §5, §6.1 — swapped from FMP
2026-07-13 after FMP's free tier turned out to plan-gate ratios,
key-metrics, AND income-statement for essentially every S&P 500 ticker,
confirmed via live 402 responses — see fmp_fundamentals_provider.py's
module docstring for that history).

EDGAR's tradeoff, stated plainly: it's completely free with no plan
tiers, ever — but it hands you RAW FILED NUMBERS (net income, total
liabilities, shares outstanding, etc.), not pre-computed ratios like FMP
would have. Every ratio below is computed here from those raw numbers,
which means:
  - XBRL tagging is genuinely inconsistent company-to-company (a
    well-documented, widely-complained-about property of XBRL, not a
    bug in this code) — some concepts will be missing for some tickers.
    Each target value tries several candidate tags, same defensive
    pattern as FMP's field-name handling, and logs a warning (not a
    silent NULL) when nothing matches.
  - EV/EBITDA and FCF yield both need MARKET CAP (shares outstanding ×
    price), which means joining EDGAR's shares-outstanding figure
    against this system's own price_history — see _get_market_cap().
    If price_history has no data yet for a ticker (e.g. mid-backfill),
    those two fields come back None rather than blocking the whole row.

One API call (`companyfacts`) returns a company's ENTIRE XBRL history in
one shot — much better than FMP's 3-endpoints-per-ticker design. Rate
limit is 10 requests/second SEC-wide (not per-key — there is no key), so
pacing lives in fundamentals_ingestion.py the same way Yahoo throttling
pacing does for price ingestion.

Required: a descriptive User-Agent header naming who's making the
request (SEC's own fair-access policy, not a technicality to skip) — see
SEC_EDGAR_USER_AGENT in .env.example. Requests without one are commonly
rejected with 403.
"""

import bisect
import os
import statistics
import sys
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import requests

from .price_provider_base import FundamentalsRow, PriceProviderError

EDGAR_BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts"
REQUEST_TIMEOUT_SECONDS = 30

# Used only if EDGAR gives no usable `filed` date for a period. 90 days is
# the longest standard 10-K deadline, so this errs towards "known too late"
# rather than letting a backtest see a report before it was public.
FALLBACK_FILING_LAG_DAYS = 90

# How old a figure may be when a period doesn't report it. Three quarters,
# because some companies break out depreciation or interest only once a year.
MAX_CARRY_FORWARD_DAYS = 300

# Period lengths in days. Fiscal calendars are not exact: years can be 52 or
# 53 weeks, and some companies have quarters of 12 or 16-17 weeks (COST).
_YEAR_DAYS = (350, 380)
_QUARTER_DAYS = (75, 125)
_PERIOD_MATCH_TOLERANCE_DAYS = 10

# Candidate XBRL concept tags per target value, tried in order — see
# module docstring re: inconsistent tagging across companies/taxonomies.
_NET_INCOME_TAGS = ("NetIncomeLoss", "ProfitLoss")
_EQUITY_TAGS = ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
_LIABILITIES_TAGS = ("Liabilities",)
# Some companies (confirmed: WMT) don't tag the combined `Liabilities`
# concept at all — only the split current/noncurrent pieces. Summed as a
# fallback when the combined tag comes back empty.
_LIABILITIES_CURRENT_TAGS = ("LiabilitiesCurrent",)
_LIABILITIES_NONCURRENT_TAGS = ("LiabilitiesNoncurrent",)
_CASH_TAGS = ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents")
_OPERATING_INCOME_TAGS = ("OperatingIncomeLoss",)
_DEPRECIATION_TAGS = ("DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "Depreciation")
# EBITDA fallback when OperatingIncomeLoss isn't tagged at all (confirmed:
# WDAY — common for SaaS/tech companies whose income statement structure
# doesn't cleanly break out an "operating income" line). Bottom-up
# formula: NetIncome + Interest + Tax + D&A. Missing pieces default to 0
# rather than blocking the whole calc, same convention as depreciation
# above — only NetIncome is treated as required.
_INTEREST_EXPENSE_TAGS = ("InterestExpense", "InterestExpenseDebt", "InterestIncomeExpenseNet")
_INCOME_TAX_TAGS = ("IncomeTaxExpenseBenefit",)
_OPERATING_CASH_FLOW_TAGS = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",  # DIS, until 2024
)
# PaymentsToAcquireProductiveAssets is the only capex tag HD, PEP, CVX and VZ
# use. Without it their capex counted as 0, which overstated fcf_yield.
_CAPEX_TAGS = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsForCapitalImprovements",
)
_EPS_TAGS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")
_SHARES_OUTSTANDING_TAGS = ("CommonStockSharesOutstanding", "CommonStockSharesIssued")
# Shares outstanding is often only in the `dei` taxonomy, not `us-gaap`.
_SHARES_OUTSTANDING_DEI_TAGS = ("EntityCommonStockSharesOutstanding",)
# Last-resort fallback for multi-class-stock companies (confirmed gap:
# CVNA/Carvana has Class A + Class B stock and no combined point-in-time
# share count surfaced under any tag above — plausibly because EDGAR's
# companyfacts/companyconcept APIs only aggregate STANDARD-taxonomy facts,
# and a dual-class entity total may only exist as a company-specific
# custom-taxonomy extension, which these APIs don't expose at all; see
# https://www.sec.gov/search-filings/edgar-application-programming-interfaces).
# Weighted-average diluted share count is a real, if approximate,
# substitute — it's the AVERAGE during the period rather than the
# point-in-time count, so market cap computed from it is an approximation,
# not exact. Better than nothing for otherwise-unavailable companies;
# flagged honestly rather than silently presented as equally precise.
_SHARES_OUTSTANDING_WEIGHTED_AVG_TAGS = (
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)


def _pad_cik(cik: str) -> str:
    return str(cik).strip().zfill(10)


class SECEdgarProvider:
    name = "sec_edgar"

    def __init__(self, user_agent: Optional[str] = None):
        self.user_agent = user_agent or os.environ.get("SEC_EDGAR_USER_AGENT")
        if not self.user_agent:
            raise PriceProviderError(
                "SEC_EDGAR_USER_AGENT is not set. See .env.example — SEC requires a "
                "descriptive User-Agent identifying who's making requests.",
                retryable=False,
            )

    def _fetch_company_facts(self, cik: str) -> dict:
        url = f"{EDGAR_BASE_URL}/CIK{_pad_cik(cik)}.json"
        try:
            resp = requests.get(url, headers={"User-Agent": self.user_agent}, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise PriceProviderError(f"EDGAR request failed for CIK {cik}: {exc}", retryable=True)

        if resp.status_code == 403:
            raise PriceProviderError(
                f"EDGAR returned 403 for CIK {cik} — check SEC_EDGAR_USER_AGENT is set "
                f"to a descriptive value (SEC rejects generic/missing User-Agents).",
                retryable=False,
            )
        if resp.status_code == 404:
            raise PriceProviderError(f"EDGAR has no company facts for CIK {cik} (404)", retryable=False)
        if resp.status_code == 429:
            raise PriceProviderError(f"EDGAR rate limit hit fetching CIK {cik}", retryable=True)
        if resp.status_code >= 500:
            raise PriceProviderError(f"EDGAR server error ({resp.status_code}) for CIK {cik}", retryable=True)
        if resp.status_code != 200:
            raise PriceProviderError(
                f"EDGAR returned {resp.status_code} for CIK {cik}: {resp.text[:200]}", retryable=False
            )

        try:
            return resp.json()
        except ValueError as exc:
            raise PriceProviderError(f"EDGAR returned non-JSON for CIK {cik}: {exc}", retryable=True)

    def fetch_fundamentals(self, ticker: str, cik: str, conn=None) -> List[FundamentalsRow]:
        """One call to EDGAR's companyfacts endpoint, then a lot of
        merging: XBRL facts arrive as one flat list PER CONCEPT (not per
        period like FMP's rows), so this pivots by period end-date first,
        then computes each target ratio from whatever raw concepts landed
        in that period's bucket.

        `conn` is optional and only used for the market-cap join (EV/EBITDA,
        FCF yield need shares × price from this system's own price_history).
        Pass None to skip those two fields entirely (e.g. in isolated tests).
        """
        facts = self._fetch_company_facts(cik)
        us_gaap = facts.get("facts", {}).get("us-gaap", {})
        dei = facts.get("facts", {}).get("dei", {})

        # When each period first became public. Each row is built only from
        # numbers filed by that date, so later restatements can't leak in.
        known_on = (
            _collect_first_filed_dates(us_gaap, _NET_INCOME_TAGS)
            or _collect_first_filed_dates(us_gaap, _EQUITY_TAGS)
        )

        # Income and cash flow figures are trailing twelve months (TTM), so
        # companies are comparable whichever quarter they last reported. EPS
        # stays quarterly: earnings_variance is defined on quarters.
        net_income_by_period = _collect_ttm_facts(us_gaap, _NET_INCOME_TAGS, known_on)
        equity_by_period = _collect_instant_facts(us_gaap, _EQUITY_TAGS, known_on)
        liabilities_by_period = _collect_instant_facts(us_gaap, _LIABILITIES_TAGS, known_on)
        if not liabilities_by_period:
            # Combined tag missing entirely (confirmed: WMT) — fall back to
            # summing the split current/noncurrent pieces. Only produces a
            # value for dates where at least one side is present; treats
            # a genuinely-missing side as 0 rather than dropping the period,
            # since many balance sheets legitimately have $0 in one of these.
            current = _collect_instant_facts(us_gaap, _LIABILITIES_CURRENT_TAGS, known_on)
            noncurrent = _collect_instant_facts(us_gaap, _LIABILITIES_NONCURRENT_TAGS, known_on)
            liabilities_by_period = _sum_period_dicts(current, noncurrent)
        cash_by_period = _collect_instant_facts(us_gaap, _CASH_TAGS, known_on)
        operating_income_by_period = _collect_ttm_facts(us_gaap, _OPERATING_INCOME_TAGS, known_on)
        depreciation_by_period = _collect_ttm_facts(us_gaap, _DEPRECIATION_TAGS, known_on)
        interest_expense_by_period = _collect_ttm_facts(us_gaap, _INTEREST_EXPENSE_TAGS, known_on)
        income_tax_by_period = _collect_ttm_facts(us_gaap, _INCOME_TAX_TAGS, known_on)
        operating_cash_flow_by_period = _collect_ttm_facts(us_gaap, _OPERATING_CASH_FLOW_TAGS, known_on)
        capex_by_period = _collect_ttm_facts(us_gaap, _CAPEX_TAGS, known_on)
        eps_by_period = _collect_quarterly_facts(us_gaap, _EPS_TAGS, known_on)
        # CONFIRMED (2026-07-14, WMT): committing to whichever source is
        # non-empty FIRST silently throws away a better-covered source.
        # WMT's us-gaap:CommonStockSharesOutstanding has data (6 points),
        # but ALL of it comes from annual 10-Ks (~once per fiscal year) —
        # `if not shares_by_period` only checks "is the dict empty," so a
        # sparse-but-present us-gaap tag blocked the code from ever
        # checking dei:EntityCommonStockSharesOutstanding, which for WMT
        # has 69 points (nearly one per quarter). Merging both instant
        # sources (rather than "first non-empty wins") means whichever
        # source actually has a value for a given date gets used; where
        # both have a value for the SAME date, us-gaap (a real
        # balance-sheet fact) takes precedence over dei's cover-page
        # disclosure, which is why it's merged second (later entries in a
        # dict-merge win).
        shares_us_gaap = _collect_instant_facts(us_gaap, _SHARES_OUTSTANDING_TAGS, known_on)
        shares_dei = _collect_instant_facts(dei, _SHARES_OUTSTANDING_DEI_TAGS, known_on)
        shares_by_period = {**shares_dei, **shares_us_gaap}
        if shares_us_gaap and shares_dei:
            shares_source = "us-gaap+dei (merged)"
        elif shares_us_gaap:
            shares_source = "us-gaap"
        elif shares_dei:
            shares_source = "dei"
        else:
            shares_source = "none found"
        if not shares_by_period:
            # Weighted-average is a DURATION concept, not instant — approximates
            # a point-in-time count but isn't one. Used only because nothing
            # more precise was found; flagged via shares_source so it's
            # traceable if the resulting market cap looks off.
            shares_by_period = _collect_duration_facts(us_gaap, _SHARES_OUTSTANDING_WEIGHTED_AVG_TAGS, known_on)
            shares_source = "weighted-average (approximate)"
        if not shares_by_period:
            shares_source = "none found"

        if not known_on and not eps_by_period:
            raise PriceProviderError(
                f"No usable XBRL facts found for {ticker} (CIK {cik}) — nothing to return.",
                retryable=False,
            )

        # Report dates: use net income's period ends as the anchor set —
        # it's the most universally-tagged duration concept and lines up
        # with how the `fundamentals` table's report_date/filed_date are
        # used downstream (point-in-time factor scoring, DESIGN.md §8.2).
        # Includes periods with no TTM value (e.g. a company's first year):
        # they still carry debt_equity, and roe is NULL.
        report_dates = sorted(known_on)

        # Prefetch this ticker's ENTIRE price history in ONE query, not one
        # per XBRL period — companies with 60-100+ quarters of filing
        # history were previously triggering that many separate round trips
        # to Supabase just for the market-cap join, which is genuinely slow
        # (confirmed 2026-07-13: this is what was making fundamentals runs
        # feel hung). See _lookup_market_cap() for the in-memory bisect
        # lookup this enables.
        price_index = _fetch_price_index(conn, ticker) if conn is not None else None

        results = []
        eps_history = []  # for trailing-window earnings_variance, built up in date order
        missing_field_counts = {"roe": 0, "debt_equity": 0, "ev_ebitda": 0, "fcf_yield": 0}
        # Diagnostic breakdown for WHY market cap (and therefore ev_ebitda/
        # fcf_yield) came back None — this is the ambiguity the original
        # warning couldn't resolve on its own; tracked precisely here so
        # one run gives a definitive answer instead of two guesses.
        market_cap_failure_reasons = {
            "no_shares_this_period": 0, "no_price_data": 0, "db_error": 0,
            "conn_not_provided": 0, "ok": 0,
        }
        # Market cap succeeding doesn't mean ev_ebitda/fcf_yield succeed —
        # both need additional inputs (operating income, liabilities, cash
        # flow). Tracked separately so "market cap was fine, something ELSE
        # was missing" (confirmed cases: WDAY, ICE, PODD) gets its own
        # diagnosis instead of silently falling through to the generic
        # "field was None for ALL periods" message with no explanation.
        ev_ebitda_failure_reasons = {"no_market_cap": 0, "no_operating_income": 0, "no_liabilities": 0, "ok": 0}
        fcf_yield_failure_reasons = {"no_market_cap": 0, "no_operating_cash_flow": 0, "ok": 0}

        for report_date_str in report_dates:
            net_income = net_income_by_period.get(report_date_str)
            equity = _nearest(equity_by_period, report_date_str)
            liabilities = _nearest(liabilities_by_period, report_date_str)
            cash = _nearest(cash_by_period, report_date_str)
            # NOTE (confirmed 2026-07-13, ~30 tickers across every sector):
            # these four used to look up via exact-match .get(report_date_str),
            # unlike equity/liabilities/cash above which use _nearest(). XBRL
            # concepts within the SAME filing don't always share identical
            # end-dates (dimensional/segment reporting quirks), so exact match
            # was systematically failing here even when the data existed a day
            # or two off — exactly why debt_equity (built from the _nearest()
            # fields) kept working while ev_ebitda/fcf_yield (built from these)
            # kept failing for every single period, with no company-specific
            # pattern to it.
            op_income = _nearest(operating_income_by_period, report_date_str)
            depreciation = _nearest(depreciation_by_period, report_date_str)
            op_cash_flow = _nearest(operating_cash_flow_by_period, report_date_str)
            capex = _nearest(capex_by_period, report_date_str)
            eps = _nearest(eps_by_period, report_date_str)
            shares = _nearest_shares(shares_by_period, report_date_str)

            roe = _safe_divide(net_income, equity)
            debt_equity = _safe_divide(liabilities, equity)  # broad definition: total liabilities / equity
            if roe is None:
                missing_field_counts["roe"] += 1
            if debt_equity is None:
                missing_field_counts["debt_equity"] += 1

            if conn is None:
                market_cap, cap_reason = None, "conn_not_provided"
            else:
                market_cap, cap_reason = _lookup_market_cap(price_index, report_date_str, shares)
            market_cap_failure_reasons[cap_reason] += 1

            interest_expense = _nearest(interest_expense_by_period, report_date_str)
            income_tax = _nearest(income_tax_by_period, report_date_str)

            ebitda = None
            if op_income is not None:
                ebitda = op_income + (depreciation or 0)
            elif net_income is not None:
                # Bottom-up fallback when OperatingIncomeLoss isn't tagged
                # at all (confirmed: WDAY, ICE, PODD — SaaS/tech companies
                # whose income statement doesn't cleanly break out an
                # "operating income" line). NetIncome + Interest + Tax +
                # D&A is a standard alternate EBITDA formula.
                ebitda = net_income + (interest_expense or 0) + (income_tax or 0) + (depreciation or 0)
            ev_ebitda = None
            if market_cap is not None and ebitda not in (None, 0) and liabilities is not None:
                enterprise_value = market_cap + liabilities - (cash or 0)
                ev_ebitda = _safe_divide(enterprise_value, ebitda)
            if ev_ebitda is None:
                missing_field_counts["ev_ebitda"] += 1
                if market_cap is None:
                    ev_ebitda_failure_reasons["no_market_cap"] += 1
                elif ebitda in (None, 0):
                    ev_ebitda_failure_reasons["no_operating_income"] += 1
                else:
                    ev_ebitda_failure_reasons["no_liabilities"] += 1
            else:
                ev_ebitda_failure_reasons["ok"] += 1

            fcf_yield = None
            if market_cap not in (None, 0) and op_cash_flow is not None:
                fcf = op_cash_flow - (capex or 0)
                fcf_yield = _safe_divide(fcf, market_cap)
            if fcf_yield is None:
                missing_field_counts["fcf_yield"] += 1
                if market_cap in (None, 0):
                    fcf_yield_failure_reasons["no_market_cap"] += 1
                else:
                    fcf_yield_failure_reasons["no_operating_cash_flow"] += 1
            else:
                fcf_yield_failure_reasons["ok"] += 1

            if eps is not None:
                eps_history.append((report_date_str, eps))
            earnings_variance = _trailing_eps_stdev(eps_history, report_date_str)

            try:
                report_date_obj = datetime.fromisoformat(report_date_str[:10]).date()
            except ValueError:
                continue

            results.append(
                FundamentalsRow(
                    ticker=ticker,
                    report_date=report_date_obj,
                    filed_date=_resolve_filed_date(known_on[report_date_str], report_date_obj),
                    roe=roe,
                    ev_ebitda=ev_ebitda,
                    fcf_yield=fcf_yield,
                    debt_equity=debt_equity,
                    earnings_variance=earnings_variance,
                )
            )

        _warn_if_mostly_missing(ticker, missing_field_counts, len(results))
        _warn_if_market_cap_mostly_failed(
            ticker, market_cap_failure_reasons, shares_source, len(results), shares_by_period, report_dates
        )
        _warn_if_ev_ebitda_mostly_failed(ticker, ev_ebitda_failure_reasons, len(results))
        _warn_if_fcf_yield_mostly_failed(ticker, fcf_yield_failure_reasons, len(results))
        return results


def _collect_duration_facts(taxonomy: dict, candidate_tags: tuple, known_on: Dict[str, Optional[str]]) -> Dict[str, float]:
    """One value per period `end`, whatever the length of the period. Only
    for share counts and (via _collect_instant_facts) balance sheet items;
    income and cash flow need _collect_ttm_facts()."""
    return _collect_merged_facts(taxonomy, candidate_tags, known_on, _any_value)


def _load_history(concept: dict) -> Dict[tuple, list]:
    """{(start, end): [(filed, value), ...]}, oldest filing first.

    `start` matters because a 10-Q reports the quarter AND the year to date
    with the same `end`. `filed` matters because figures get restated.
    `start` is None for balance sheet items."""
    history = {}
    for unit_values in concept.get("units", {}).values():
        for entry in unit_values:
            if entry.get("end") is None or entry.get("val") is None:
                continue
            start = date.fromisoformat(entry["start"]) if entry.get("start") else None
            span = (start, date.fromisoformat(entry["end"]))
            history.setdefault(span, []).append((entry.get("filed") or "", entry["val"]))
    for versions in history.values():
        versions.sort(key=lambda version: version[0])
    return history


def _as_of(versions: list, cutoff: str) -> Optional[tuple]:
    """Latest (filed, value) filed on or before `cutoff`, or None."""
    visible = [version for version in versions if version[0] <= cutoff]
    return visible[-1] if visible else None


def _values_per_end(concept: dict, known_on: Dict[str, Optional[str]], value_at) -> Dict[str, float]:
    """value_at(history, end, cutoff) for every period end, where cutoff is
    the day that period became public. Ends with no value are left out."""
    history = _load_history(concept)
    first_filed = {}
    for (_, end), versions in history.items():
        first_filed[end] = min(versions[0][0], first_filed.get(end, versions[0][0]))
    by_period = {}
    for end, own_first_filed in first_filed.items():
        value = value_at(history, end, known_on.get(end.isoformat()) or own_first_filed)
        if value is not None:
            by_period[end.isoformat()] = value
    return by_period


def _is_length(start: Optional[date], end: date, bounds: tuple) -> bool:
    return start is not None and bounds[0] <= (end - start).days <= bounds[1]


def _any_value(history: Dict[tuple, list], end: date, cutoff: str) -> Optional[float]:
    found = [_as_of(versions, cutoff) for span, versions in history.items() if span[1] == end]
    found = [version for version in found if version]
    return found[-1][1] if found else None


def _ttm_value(history: Dict[tuple, list], end: date, cutoff: str) -> Optional[float]:
    """At a fiscal year end, the reported annual figure. Otherwise:

        last full year + this year to date - same part of last year

    Not a sum of four quarters, because most companies report cash flow
    only as year to date, and Q4 is rarely reported on its own."""
    this_period = {}
    for (start, e), versions in history.items():
        version = _as_of(versions, cutoff)
        if e == end and start is not None and version:
            this_period[start] = version[1]
    for start, val in this_period.items():
        if _is_length(start, end, _YEAR_DAYS):
            return val
    for start, val in this_period.items():
        for (year_start, year_end), year_versions in history.items():
            year = _as_of(year_versions, cutoff)
            if year_end != start - timedelta(days=1) or not _is_length(year_start, year_end, _YEAR_DAYS) or not year:
                continue
            for (prior_start, prior_end), prior_versions in history.items():
                length_gap = abs((prior_end - year_start) - (end - start)).days
                if prior_start != year_start or length_gap > _PERIOD_MATCH_TOLERANCE_DAYS:
                    continue
                # Same vintage as the annual figure: subtracting a restated
                # part from an unrestated year gives a meaningless number.
                prior = _as_of(prior_versions, year[0])
                if prior:
                    return year[1] + val - prior[1]
    return None


def _quarter_value(history: Dict[tuple, list], end: date, cutoff: str) -> Optional[float]:
    """The single quarter ending at `end`. If it isn't reported (usually
    Q4), the full year minus the first nine months. For EPS that is a close
    approximation, because the share count moves during the year."""
    for (start, e), versions in history.items():
        version = _as_of(versions, cutoff)
        if e == end and _is_length(start, end, _QUARTER_DAYS) and version:
            return version[1]
    for (start, e), year_versions in history.items():
        year = _as_of(year_versions, cutoff)
        if e != end or not _is_length(start, end, _YEAR_DAYS) or not year:
            continue
        for (other_start, other_end), versions in history.items():
            nine_months = _as_of(versions, year[0])
            if other_start == start and _is_length(other_end, end, _QUARTER_DAYS) and nine_months:
                return year[1] - nine_months[1]
    return None


def _collect_merged_facts(taxonomy, candidate_tags, known_on, value_at) -> Dict[str, float]:
    """A period that can't be built is left out (NULL), never approximated.
    Tags are tried in order per period, so a sparse first tag (confirmed:
    CAT has only annual NetIncomeLoss; JNJ switched equity tags in 2023)
    doesn't hide a fuller second one."""
    by_period = {}
    for tag in candidate_tags:
        by_period = {**_values_per_end(taxonomy.get(tag, {}), known_on, value_at), **by_period}
    return by_period


def _collect_ttm_facts(taxonomy: dict, candidate_tags: tuple, known_on: Dict[str, Optional[str]]) -> Dict[str, float]:
    return _collect_merged_facts(taxonomy, candidate_tags, known_on, _ttm_value)


def _collect_quarterly_facts(taxonomy: dict, candidate_tags: tuple, known_on: Dict[str, Optional[str]]) -> Dict[str, float]:
    return _collect_merged_facts(taxonomy, candidate_tags, known_on, _quarter_value)


def _collect_first_filed_dates(taxonomy: dict, candidate_tags: tuple) -> Dict[str, Optional[str]]:
    """Every period end reported under these tags, with its earliest `filed`
    date (None if EDGAR gave none).

    A period is repeated as a prior-year comparative in later filings, so
    the same `end` appears with several `filed` dates. The earliest one is
    when the market first saw the period."""
    first_filed = {}
    for tag in candidate_tags:
        for unit_values in taxonomy.get(tag, {}).get("units", {}).values():
            for entry in unit_values:
                end, filed = entry.get("end"), entry.get("filed")
                if end is None or entry.get("val") is None:
                    continue
                known = first_filed.setdefault(end, None)
                if filed and (known is None or filed < known):
                    first_filed[end] = filed
    return first_filed


def _resolve_filed_date(filed_str: Optional[str], report_date: date) -> date:
    """Never returns report_date itself: a missing or malformed `filed`
    must not quietly turn into "public on the last day of the quarter"."""
    try:
        return date.fromisoformat(filed_str[:10])
    except (TypeError, ValueError):
        return report_date + timedelta(days=FALLBACK_FILING_LAG_DAYS)


def _collect_instant_facts(taxonomy: dict, candidate_tags: tuple, known_on: Dict[str, Optional[str]]) -> Dict[str, float]:
    """Instant concepts (balance sheet items) only have an `end` date
    (a point in time, not a period) — same dict shape as duration facts
    so both can be looked up the same way."""
    return _collect_duration_facts(taxonomy, candidate_tags, known_on)


def _sum_period_dicts(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    """Sums two per-period dicts by date, treating a missing side as 0
    rather than dropping the period — used for the Liabilities =
    LiabilitiesCurrent + LiabilitiesNoncurrent fallback. Returns {} if
    BOTH inputs are empty (nothing to sum), so callers can still tell
    "no data at all" from "data present, summed to zero"."""
    if not a and not b:
        return {}
    dates = set(a.keys()) | set(b.keys())
    return {d: a.get(d, 0) + b.get(d, 0) for d in dates}


def _nearest(by_period: Dict[str, float], target_date_str: str) -> Optional[float]:
    """Balance-sheet (instant) concepts don't always land on the exact
    same date as the income-statement anchor date — find the closest
    available date at or before the target rather than requiring an
    exact match, which would drop most rows for no good reason.

    Never more than MAX_CARRY_FORWARD_DAYS back: when a company stops using
    a tag, its last value would otherwise be reused for years."""
    if not by_period:
        return None
    if target_date_str in by_period:
        return by_period[target_date_str]
    candidates = [d for d in by_period if d <= target_date_str]
    if not candidates:
        return None
    latest = max(candidates)
    age_days = (date.fromisoformat(target_date_str) - date.fromisoformat(latest)).days
    return by_period[latest] if age_days <= MAX_CARRY_FORWARD_DAYS else None


def _nearest_shares(by_period: Dict[str, float], target_date_str: str, max_days_tolerance: int = 45) -> Optional[float]:
    """Shares-outstanding specifically needs a DIFFERENT search direction
    than _nearest(): cover-page disclosures (dei:EntityCommonStockSharesOutstanding)
    are dated shortly AFTER the fiscal period end (confirmed against a live
    AAPL response: shares dated 2009-10-16 for a period ending 2009-09-26),
    not at/before it like true balance-sheet facts. _nearest()'s at-or-before
    logic systematically finds nothing for any company relying on this tag
    (confirmed real case: CVNA) — this searches both directions instead,
    picking whichever date is closest in absolute terms, within a tolerance
    window (share counts don't meaningfully change day-to-day, so a nearby
    date either direction is a reasonable stand-in)."""
    if not by_period:
        return None
    if target_date_str in by_period:
        return by_period[target_date_str]
    try:
        target = date.fromisoformat(target_date_str[:10])
    except ValueError:
        return None
    best_date_str, best_diff = None, None
    for d in by_period:
        try:
            d_date = date.fromisoformat(d[:10])
        except ValueError:
            continue
        diff = abs((d_date - target).days)
        if diff <= max_days_tolerance and (best_diff is None or diff < best_diff):
            best_diff, best_date_str = diff, d
    return by_period[best_date_str] if best_date_str is not None else None


def _safe_divide(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _trailing_eps_stdev(eps_history: list, up_to_date_str: str) -> Optional[float]:
    """Same trailing-4-quarter EPS stdev proxy used in fmp_fundamentals_provider.py —
    kept identical so earnings_variance means the same thing regardless of
    which provider produced it."""
    window = [v for d, v in eps_history if d <= up_to_date_str][-4:]
    if len(window) < 2:
        return None
    return statistics.pstdev(window)


def _fetch_price_index(conn, ticker: str):
    """ONE query for this ticker's entire price history, sorted ascending —
    replaces what used to be a separate query per XBRL period (60-100+
    round trips for companies with long filing histories). Returns
    (dates, closes) as parallel lists for bisect lookup, or None if the
    query itself raised (a real DB error, kept distinct from "no rows")."""
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT date, close FROM price_history
                    WHERE ticker = %s AND close IS NOT NULL
                    ORDER BY date ASC
                    """,
                    (ticker,),
                )
                rows = cur.fetchall()
    except Exception as exc:
        print(f"ERROR: price_history prefetch failed for {ticker}: {exc}", file=sys.stderr)
        return None
    dates = [d.isoformat() for d, _ in rows]
    closes = [float(c) for _, c in rows]
    return dates, closes


def _lookup_market_cap(price_index, report_date_str: str, shares_outstanding: Optional[float]):
    """In-memory nearest-at-or-before lookup against the prefetched price
    index — O(log n) via bisect instead of a database round trip.

    Returns (market_cap, reason). `reason` is one of:
      - "ok"                    market cap computed successfully
      - "no_shares_this_period" no shares-outstanding XBRL value for this
                                 specific period (may still have one for
                                 OTHER periods — this is per-period, not
                                 "this company has no shares data at all")
      - "no_price_data"         shares were available, but price_history
                                 has no row at or before this date for this
                                 ticker (common mid-backfill, or if the
                                 report date predates the backfill window)
      - "db_error"              the prefetch query raised — see the printed
                                 exception, since silently swallowing this
                                 would turn a real bug into "no data"
    """
    if not shares_outstanding:
        return None, "no_shares_this_period"
    if price_index is None:
        return None, "db_error"
    dates, closes = price_index
    if not dates:
        return None, "no_price_data"
    idx = bisect.bisect_right(dates, report_date_str) - 1
    if idx < 0:
        return None, "no_price_data"
    return closes[idx] * shares_outstanding, "ok"


def _warn_if_ev_ebitda_mostly_failed(ticker: str, reasons: dict, total_periods: int):
    """Covers the case market cap succeeds but ev_ebitda still fails for
    every period (confirmed: WDAY, ICE, PODD) — the market-cap-specific
    warning above correctly stays silent in that case (market cap DID
    work), which otherwise left this failure mode with no diagnosis at
    all beyond the generic 'field was None' message.

    IMPORTANT: prints a full breakdown as a fallback when no single reason
    accounts for literally every period — confirmed as the dominant real
    pattern (2026-07-13, ~30 tickers across every sector went completely
    silent here) since a company's 60-80 quarters of history very often
    fail for a MIX of reasons (e.g. price_history only covers the most
    recent ~3 years, so older periods fail on "no market cap" while
    recent ones fail on a missing tag) — no single reason ever hit 100%,
    so the single-reason checks below never fired, even though the field
    genuinely failed for every period. Silence was a diagnostic bug, not
    an absence of something to report.
    """
    if total_periods == 0 or reasons["ok"] > 0:
        return
    if reasons["no_market_cap"] == total_periods:
        return  # already covered by _warn_if_market_cap_mostly_failed
    if reasons["no_operating_income"] == total_periods:
        print(
            f"WARNING: ev_ebitda never computed for {ticker} — market cap was fine, but "
            f"neither OperatingIncomeLoss NOR the NetIncome+Interest+Tax+D&A fallback "
            f"produced a usable EBITDA for ANY period. This company's filings likely "
            f"don't tag NetIncomeLoss/ProfitLoss either, or EBITDA computed to exactly 0.",
            file=sys.stderr,
        )
    elif reasons["no_liabilities"] == total_periods:
        print(
            f"WARNING: ev_ebitda never computed for {ticker} — market cap and operating "
            f"income were fine, but no Liabilities value (combined or current+noncurrent "
            f"sum) found for ANY period.",
            file=sys.stderr,
        )
    else:
        print(
            f"WARNING: ev_ebitda never computed for {ticker} across all {total_periods} "
            f"periods, but no single reason dominates — likely different periods failing "
            f"for different reasons (e.g. older periods lacking market cap, recent ones "
            f"lacking a tag). Breakdown: {reasons}",
            file=sys.stderr,
        )


def _warn_if_fcf_yield_mostly_failed(ticker: str, reasons: dict, total_periods: int):
    """Same as _warn_if_ev_ebitda_mostly_failed, for fcf_yield's other
    input (operating cash flow) when market cap wasn't the problem. Same
    mixed-reasons fallback applies — see that function's docstring."""
    if total_periods == 0 or reasons["ok"] > 0:
        return
    if reasons["no_market_cap"] == total_periods:
        return  # already covered by _warn_if_market_cap_mostly_failed
    if reasons["no_operating_cash_flow"] == total_periods:
        print(
            f"WARNING: fcf_yield never computed for {ticker} — market cap was fine, but no "
            f"NetCashProvidedByUsedInOperatingActivities XBRL value found for ANY period. "
            f"This company's filings may tag operating cash flow under a different concept.",
            file=sys.stderr,
        )
    else:
        print(
            f"WARNING: fcf_yield never computed for {ticker} across all {total_periods} "
            f"periods, but no single reason dominates — likely different periods failing "
            f"for different reasons. Breakdown: {reasons}",
            file=sys.stderr,
        )


def _warn_if_market_cap_mostly_failed(
    ticker: str, reasons: dict, shares_source: str, total_periods: int,
    shares_by_period: Dict[str, float] = None, report_dates: list = None,
):
    """Resolves the ambiguity the original ev_ebitda/fcf_yield warning
    couldn't: prints exactly which failure mode dominated, so this is
    diagnosable from one run instead of two guesses."""
    if total_periods == 0 or reasons["ok"] > 0 or reasons["conn_not_provided"] == total_periods:
        return  # at least some periods worked, or conn was intentionally omitted — nothing to flag
    if reasons["no_shares_this_period"] == total_periods:
        if shares_by_period:
            # The tag WAS found (confirmed: CVNA) — so this isn't a
            # missing-concept problem, it's every period's date failing
            # to find a match. Print the actual date ranges so the
            # mismatch is visible instead of another guess.
            shares_dates = sorted(shares_by_period.keys())
            report_range = f"{min(report_dates)} to {max(report_dates)}" if report_dates else "unknown"
            print(
                f"WARNING: market cap never computed for {ticker} — shares-outstanding "
                f"tag WAS found ({shares_source}), but no per-period date match ever "
                f"succeeded. Shares data spans {shares_dates[0]} to {shares_dates[-1]}; "
                f"report dates span {report_range}. Likely a date-alignment issue "
                f"(possibly a multi-share-class company) rather than a missing tag.",
                file=sys.stderr,
            )
        else:
            print(
                f"WARNING: market cap never computed for {ticker} — no shares-outstanding "
                f"XBRL value found for ANY period (shares source checked: {shares_source}). "
                f"This company's filings may tag shares outstanding under a concept not in "
                f"_SHARES_OUTSTANDING_TAGS/_SHARES_OUTSTANDING_DEI_TAGS.",
                file=sys.stderr,
            )
    elif reasons["no_price_data"] == total_periods:
        print(
            f"WARNING: market cap never computed for {ticker} — shares outstanding WAS "
            f"found, but price_history has no matching rows for this ticker at any of "
            f"the {total_periods} report dates. Check price ingestion actually succeeded "
            f"for {ticker} (SELECT count(*) FROM price_history WHERE ticker = '{ticker}').",
            file=sys.stderr,
        )
    elif reasons["db_error"] > 0:
        print(
            f"WARNING: market cap lookup hit a database error for {ticker} on "
            f"{reasons['db_error']}/{total_periods} periods — see the ERROR line(s) above "
            f"for the actual exception.",
            file=sys.stderr,
        )
    else:
        # No single reason hit 100% of periods, but market cap still failed
        # for ALL of them (reasons["ok"] == 0) — a MIX of failure modes
        # across different periods (confirmed 2026-07-13: this was the
        # dominant real pattern across ~30 tickers spanning every sector,
        # e.g. older periods failing on price_history coverage while
        # different periods fail on shares-date alignment). Missing this
        # branch meant BOTH this function AND _warn_if_ev_ebitda_mostly_failed/
        # _warn_if_fcf_yield_mostly_failed stayed silent — those defer to
        # this one whenever their own "no_market_cap" reason hits 100%,
        # so a gap here was a gap everywhere ev_ebitda/fcf_yield depend on
        # market cap.
        print(
            f"WARNING: market cap never computed for {ticker} across all {total_periods} "
            f"periods, but no single reason dominates — different periods are failing for "
            f"different reasons (e.g. some too old for price_history's backfill window, "
            f"others failing shares-date alignment). Breakdown: {reasons}",
            file=sys.stderr,
        )


def _warn_if_mostly_missing(ticker: str, missing_counts: dict, total_periods: int):
    if total_periods == 0:
        return
    for field_name, missing_count in missing_counts.items():
        if missing_count == total_periods:
            print(
                f"WARNING: EDGAR fundamentals field '{field_name}' was None for ALL "
                f"{total_periods} periods for {ticker}. Likely a missing/differently-tagged "
                f"XBRL concept for this company, or (for ev_ebitda/fcf_yield) no matching "
                f"price_history data to compute market cap from.",
                file=sys.stderr,
            )
