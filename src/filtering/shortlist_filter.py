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
    held_tickers: Sequence[str],
    sectors: Dict[str, str],
    returns: pd.DataFrame,
    *,
    max_names_per_sector: int,
    correlation_threshold: float,
    min_history_days: int,
) -> List[Decision]:
    """Walks `candidates` best-ranked first and accepts greedily, so a
    later near-duplicate of an accepted name is the one that gets dropped.

    returns: daily returns, one column per ticker (candidates and holdings).
    """
    corr_matrix = returns.corr() if not returns.empty else pd.DataFrame()

    sector_counts: Dict[str, int] = {}
    for held in held_tickers:
        sector = sectors.get(held)
        if sector:
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

    accepted: List[str] = []
    decisions: List[Decision] = []

    for ticker, _ in candidates:
        excluded_due_to = None
        correlation_flag = False
        sector_cap_flag = False

        compare_against = [t for t in accepted + list(held_tickers) if t in corr_matrix.columns]
        has_history = ticker in returns.columns and returns[ticker].notna().sum() >= min_history_days - 1
        if has_history and compare_against:
            correlations = corr_matrix.loc[ticker, compare_against].abs()
            if correlations.max() > correlation_threshold:
                correlation_flag = True
                excluded_due_to = f"correlation ({correlations.idxmax()}, r={correlations.max():.2f})"

        sector = sectors.get(ticker)
        if excluded_due_to is None and sector:
            names_if_accepted = sector_counts.get(sector, 0) + 1
            if names_if_accepted > max_names_per_sector:
                sector_cap_flag = True
                excluded_due_to = f"sector_cap ({sector}, would be {names_if_accepted} names > max {max_names_per_sector})"

        final_rank = None
        if excluded_due_to is None:
            accepted.append(ticker)
            if sector:
                sector_counts[sector] = sector_counts.get(sector, 0) + 1
            final_rank = len(accepted)

        decisions.append(Decision(ticker, has_history, correlation_flag, sector_cap_flag, excluded_due_to, final_rank))

    return decisions
