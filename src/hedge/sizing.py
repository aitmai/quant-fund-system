"""
Hedge sleeve contract sizing — Phase 9, DESIGN.md §3 fix #7:
"Sizing in contracts, not raw dollars: contracts = floor(target_dollar_
allocation / (contract_multiplier x premium)) — accepts rounding rather
than assuming fractional/continuous dollar positions."

That formula limits what the puts COST, not how much stock they cover. A
~30-delta put costs about 1% of the shares it covers, so spending 10% of
NAV on them covers roughly ten times the fund and turns the hedge into a
large net short position. contracts_to_cover() adds the missing limit:
never more puts than there is stock to protect.

Pure functions, no I/O — options-chain fetching and the dollar inputs
(the dual-sleeve split of NAV) live elsewhere.
"""

import math
from typing import Optional

STANDARD_EQUITY_OPTION_MULTIPLIER = 100  # SPY puts: 1 contract = 100 shares


def contracts_for_target_allocation(
    target_dollar_allocation: float,
    premium: float,
    contract_multiplier: int = STANDARD_EQUITY_OPTION_MULTIPLIER,
) -> Optional[int]:
    """floor(target_dollar_allocation / (contract_multiplier * premium)).

    Returns None (not 0, not an exception) when premium is missing or
    non-positive — a $0/None premium means the chain quote wasn't
    usable, which is a different situation from a genuine "size to 0
    contracts" decision, and callers (the daily hedge-sizing job) should
    be able to tell the two apart rather than silently logging a 0.

    Returns 0 when the target allocation genuinely doesn't cover even
    one contract at the current premium — that IS a legitimate sizing
    outcome (small target allocation relative to a pricey put), not an
    error.
    """
    if premium is None or premium <= 0:
        return None
    if target_dollar_allocation is None or target_dollar_allocation < 0:
        return None
    cost_per_contract = contract_multiplier * premium
    return math.floor(target_dollar_allocation / cost_per_contract)


def contracts_to_cover(
    equity_value: float,
    underlying_price: float,
    contract_multiplier: int = STANDARD_EQUITY_OPTION_MULTIPLIER,
) -> Optional[int]:
    """floor(equity_value / (contract_multiplier * underlying_price)): the
    most puts that can be held without covering more stock than exists.

    Assumes the stock moves one-for-one with SPY (beta 1). Returns None for
    unusable inputs, same convention as contracts_for_target_allocation."""
    if underlying_price is None or underlying_price <= 0:
        return None
    if equity_value is None or equity_value < 0:
        return None
    return math.floor(equity_value / (contract_multiplier * underlying_price))


def size_put_hedge(
    budget: float, premium: float, equity_value: float, underlying_price: float
) -> Optional[int]:
    """Contracts to hold: as many as the budget buys, but never more than
    cover the stock. None if either limit can't be computed."""
    affordable = contracts_for_target_allocation(budget, premium)
    cover = contracts_to_cover(equity_value, underlying_price)
    if affordable is None or cover is None:
        return None
    return min(affordable, cover)
