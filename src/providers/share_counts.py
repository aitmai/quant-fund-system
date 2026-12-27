"""
Share counts from SEC filings, matched to a price on the same split basis.

EDGAR's companyfacts lists every version of a share count. NVDA's count for
2024-01-28 appears as 2.464bn (filed 2024-02-21) and again as 24.643bn
(filed 2025-02-26, restated for the June 2024 split). So a count needs two
dates: `as_of`, the day it describes, and `filed`, the day it was published.
`filed` decides both whether the count was public yet and which splits it
already includes.
"""

from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Dict, List, Optional, Tuple


# Shell companies report placeholder counts of 100 or 1,000 shares before a
# merger or listing (SW, SKYD). No listed company has this few.
PLACEHOLDER_SHARES = 10_000


@dataclass(frozen=True)
class ShareCount:
    as_of: str  # ISO dates, as EDGAR gives them
    shares: float
    filed: Optional[str] = None

    @property
    def split_basis(self) -> str:
        """The count includes every split up to this day. Filings restate
        share counts for splits that happen before they are published."""
        return self.filed or self.as_of


def collect_share_counts(taxonomy: dict, candidate_tags: tuple) -> List[ShareCount]:
    """Every reported version of the first tag that has data."""
    for tag in candidate_tags:
        counts = [
            ShareCount(entry["end"], entry["val"], entry.get("filed"))
            for unit_values in taxonomy.get(tag, {}).get("units", {}).values()
            for entry in unit_values
            if entry.get("end") and entry.get("val") is not None
        ]
        if counts:
            return counts
    return []


def first_filed_dates(taxonomy: dict, candidate_tags: tuple) -> Dict[str, str]:
    """{period end: the first day any of the tags was published for it}.
    Periods with no `filed` date are left out."""
    first_filed: Dict[str, str] = {}
    for tag in candidate_tags:
        for unit_values in taxonomy.get(tag, {}).get("units", {}).values():
            for entry in unit_values:
                end, filed = entry.get("end"), entry.get("filed")
                if end and filed:
                    first_filed[end] = min(filed, first_filed.get(end, filed))
    return first_filed


def select_share_count(
    sources: List[List[ShareCount]], report_date: str, known_by: Optional[str], max_days_tolerance: int = 45
) -> Optional[ShareCount]:
    """The count nearest report_date, in either direction, using only what
    was public on `known_by` (None if that day isn't known). Cover-page
    counts are dated a few weeks AFTER the period they are filed with, hence
    both directions.

    `sources` is in order of preference, for dates that more than one covers.
    Within a source, the latest version already public wins.
    """
    public: Dict[str, ShareCount] = {}
    for source in reversed(sources):
        latest: Dict[str, ShareCount] = {}
        for count in source:
            if known_by and count.filed and count.filed > known_by:
                continue
            current = latest.get(count.as_of)
            if current is None or (count.filed or "") >= (current.filed or ""):
                latest[count.as_of] = count
        public.update(latest)

    def distance(count: ShareCount) -> int:
        return abs((date.fromisoformat(count.as_of[:10]) - date.fromisoformat(report_date[:10])).days)

    # Some filings are off by 1,000 (WAT's 2024 10-K tags 59,388 shares
    # instead of 59 million). Skip a count that far from its neighbours; no
    # split comes close to that size.
    within_a_year = [c.shares for c in public.values() if distance(c) <= 400]
    typical = median([s for s in within_a_year if s >= PLACEHOLDER_SHARES] or within_a_year or [0])
    nearby = [
        c for c in public.values()
        if distance(c) <= max_days_tolerance and typical / 300 < c.shares < typical * 300
    ]
    return min(nearby, key=distance, default=None)


def shares_on_price_basis(count: ShareCount, price_date: str, splits: List[Tuple[str, float]]) -> float:
    """`count` restated to the split basis of an as-traded price.

    `splits` is [(ex_date, ratio)]. A split between the two dates is in one
    figure and not the other. Every other split is in both or in neither.
    """
    shares = count.shares
    for ex_date, ratio in splits:
        if price_date < ex_date <= count.split_basis:
            shares /= ratio
        elif count.split_basis < ex_date <= price_date:
            shares *= ratio
    return shares
