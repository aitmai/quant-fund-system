"""
Stage 4 accept/reject rules — DESIGN.md §3 Stage 4.

Pure function, no I/O — scripts/run_correlation_filter_cron.py does the
reading and writing. Kept separate so the rules can be tested, and
replayed over many days, without a database.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class Decision:
    """The outcome for one candidate. final_rank is None when excluded."""
    ticker: str
    has_history: bool
    correlation_flag: bool
    sector_cap_flag: bool
    excluded_due_to: Optional[str]
    final_rank: Optional[int]


def filter_shortlist(
    candidates: Sequence[Tuple[str, float]],
    held_values: Dict[str, float],
    sectors: Dict[str, str],
    returns: pd.DataFrame,
    *,
    max_names_per_sector: int,
    max_sector_dollars: Optional[float],
    candidate_dollars: float,
    correlation_threshold: float,
    min_history_days: int,
) -> List[Decision]:
    """Walks `candidates` best-ranked first and accepts greedily, so a
    later near-duplicate of an accepted name is the one that gets dropped.

    Two sector limits, because they answer different questions:
      - max_names_per_sector: is TODAY'S list too concentrated? Counts
        only names accepted in this call, never existing holdings.
      - max_sector_dollars: is the BOOK too concentrated? Holdings plus
        today's accepted names, in dollars. None switches it off.

    held_values: market value per held ticker.
    returns: daily returns, one column per ticker (candidates and holdings).
    candidate_dollars: rough size of one new position. Stage 5 works out
        the real size later; against a cap of 15% of NAV the difference
        is a rounding error.

    A ticker with no known sector is subject to neither sector limit.
    """
    corr_matrix = returns.corr() if not returns.empty else pd.DataFrame()

    sector_dollars: Dict[str, float] = {}
    for held, value in held_values.items():
        sector = sectors.get(held)
        if sector:
            sector_dollars[sector] = sector_dollars.get(sector, 0.0) + value

    names_today: Dict[str, int] = {}
    accepted: List[str] = []
    decisions: List[Decision] = []

    for ticker, _ in candidates:
        excluded_due_to = None
        correlation_flag = False
        sector_cap_flag = False
        has_history = ticker in returns.columns and returns[ticker].notna().sum() >= min_history_days - 1

        if ticker in held_values:
            excluded_due_to = "already_held"

        compare_against = [t for t in accepted + list(held_values) if t in corr_matrix.columns]
        if excluded_due_to is None and has_history and compare_against:
            correlations = corr_matrix.loc[ticker, compare_against].abs()
            if correlations.max() > correlation_threshold:
                correlation_flag = True
                excluded_due_to = f"correlation ({correlations.idxmax()}, r={correlations.max():.2f})"

        sector = sectors.get(ticker)
        if excluded_due_to is None and sector:
            names_if_accepted = names_today.get(sector, 0) + 1
            dollars_if_accepted = sector_dollars.get(sector, 0.0) + candidate_dollars
            if names_if_accepted > max_names_per_sector:
                sector_cap_flag = True
                excluded_due_to = (
                    f"sector_cap ({sector}, would be {names_if_accepted} names today > max {max_names_per_sector})"
                )
            elif max_sector_dollars is not None and dollars_if_accepted > max_sector_dollars:
                sector_cap_flag = True
                excluded_due_to = (
                    f"sector_cap ({sector}, book would be ${dollars_if_accepted:,.0f} > max ${max_sector_dollars:,.0f})"
                )
            else:
                names_today[sector] = names_if_accepted
                sector_dollars[sector] = dollars_if_accepted

        final_rank = None
        if excluded_due_to is None:
            accepted.append(ticker)
            final_rank = len(accepted)

        decisions.append(Decision(ticker, has_history, correlation_flag, sector_cap_flag, excluded_due_to, final_rank))

    return decisions
