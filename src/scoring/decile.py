"""
Per-factor, sector-relative decile ranks (1-10).

Why this exists: `factor_scores.decile_rank` shipped as a single,
always-NULL column. DESIGN.md's fix #5 removed the fixed-weight
composite that column was presumably built around, so a single decile
has no defined meaning any more -- a decile *of what*? Rather than
inventing a composite to revive that one column (DESIGN.md removed it
on purpose), each factor gets its own decile: momentum_decile,
quality_decile, value_decile and lowvol_decile (migration 006). The
legacy single `decile_rank` column is left NULL, deliberately.

Definition, consistent with the two design calls already locked in for
z-scoring (see zscore.py and run_factor_scoring.py):
  - Sector-relative, not universe-wide. A ticker is ranked only
    against tickers in its own sector, exactly as its z-score is.
  - Decile 1 is the lowest score in the sector, decile 10 the
    highest. The input here is the factor's z-score dict, so "highest"
    means "strongest on that factor as the factor is already oriented"
    (e.g. for low-volatility, the highest lowvol_z is the lowest-vol
    ticker -- see momentum_lowvol.py).
  - Missing stays missing. This function only ever sees tickers that
    have a score -- a ticker absent from the input dict is absent from
    the result, so its decile column stays NULL. Nothing is imputed.

Tie handling (deterministic, by construction):
  Tickers in a sector are ordered by (score, ticker) ascending and the
  decile is taken from that ordinal position:
      decile = floor(position * 10 / n) + 1, capped at 10
  where position is 0-based and n is the number of scored tickers in
  the sector. Sorting on the ticker as a tie-breaker makes the result
  independent of dict/input ordering, so the same inputs always
  produce the same deciles. The trade-off, chosen deliberately: tied
  tickers can land in adjacent deciles instead of sharing one. The
  alternative (average/fractional ranks) keeps ties together but makes
  decile sizes uneven and the result harder to reproduce by hand;
  balanced, reproducible deciles matter more here, and the underlying
  z-scores -- where the tie is still visible -- are stored alongside.

A sector with fewer than 2 scored tickers gets no deciles at all,
mirroring sector_zscore: with one ticker there is no cross-section to
rank against, and calling it "decile 1" (or 10) would be a claim, not
a measurement. Small sectors (2-9 tickers) do get deciles, but not
every decile value will be used -- that is expected, not an error.
"""

from typing import Dict


def sector_decile_rank(
    scores: Dict[str, float], sector_map: Dict[str, str]
) -> Dict[str, int]:
    """Decile rank (1-10) of each ticker's score, WITHIN its sector.

    `scores` is a {ticker: score} dict as produced by sector_zscore /
    average_available_zscores; `sector_map` is {ticker: sector}, with a
    missing entry falling back to "Unknown", same as sector_zscore.
    Returns {ticker: decile} containing exactly the tickers that could
    be ranked -- see the module docstring for the rules.
    """
    if not scores:
        return {}

    by_sector: Dict[str, list] = {}
    for ticker, value in scores.items():
        by_sector.setdefault(sector_map.get(ticker, "Unknown"), []).append((ticker, value))

    deciles: Dict[str, int] = {}
    for sector in sorted(by_sector):
        members = by_sector[sector]
        if len(members) < 2:
            continue
        # (value, ticker): value orders the ranking, ticker makes ties
        # deterministic regardless of the input dict's ordering.
        ordered = sorted(members, key=lambda item: (item[1], item[0]))
        n = len(ordered)
        for position, (ticker, _value) in enumerate(ordered):
            deciles[ticker] = min(10, (position * 10) // n + 1)
    return deciles
