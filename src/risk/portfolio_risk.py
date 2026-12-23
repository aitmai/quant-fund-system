"""
Portfolio-level risk — DESIGN.md §3 Stage 6. Pure calculations, no I/O.

Weights are fractions of NAV, so cash lowers volatility and beta the way it
does in the real fund. Volatility and sector weights are returned in
percent, the unit the Portfolio Risk screen prints.

Missing data gives None, never a partial figure presented as the whole: if
holdings worth more than 5% of the long sleeve have too little price
history, portfolio volatility and beta are not reported.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_OBSERVATIONS = 60
MIN_COVERAGE = 0.95


def usable_tickers(returns: pd.DataFrame, weights: Dict[str, float]) -> List[str]:
    return [t for t in weights if t in returns.columns and returns[t].count() >= MIN_OBSERVATIONS]


def coverage(tickers: List[str], weights: Dict[str, float]) -> float:
    """Share of the long sleeve's value held in `tickers`."""
    total = sum(weights.values())
    return sum(weights[t] for t in tickers) / total if total else 0.0


def portfolio_volatility_pct(returns: pd.DataFrame, weights: Dict[str, float]) -> Optional[float]:
    """Annualized, from the full covariance matrix of the holdings."""
    tickers = usable_tickers(returns, weights)
    if not tickers or coverage(tickers, weights) < MIN_COVERAGE:
        return None
    covariance = returns[tickers].cov(min_periods=MIN_OBSERVATIONS)
    if covariance.isna().any().any():
        return None  # two holdings whose histories barely overlap
    w = np.array([weights[t] for t in tickers])
    variance = float(w @ covariance.to_numpy() @ w)
    return float(np.sqrt(max(variance, 0.0) * TRADING_DAYS) * 100)


def portfolio_beta(returns: pd.DataFrame, weights: Dict[str, float], market: pd.Series) -> Optional[float]:
    """NAV-weighted sum of each holding's beta to the market series."""
    tickers = usable_tickers(returns, weights)
    if not tickers or coverage(tickers, weights) < MIN_COVERAGE:
        return None
    beta = 0.0
    for ticker in tickers:
        pair = pd.concat([returns[ticker], market], axis=1, join="inner").dropna()
        if len(pair) < MIN_OBSERVATIONS:
            return None
        market_variance = pair.iloc[:, 1].var()
        if not market_variance > 0:
            return None
        beta += weights[ticker] * pair.iloc[:, 0].cov(pair.iloc[:, 1]) / market_variance
    return float(beta)


def sector_weights_pct(weights: Dict[str, float], sectors: Dict[str, Optional[str]]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for ticker, weight in weights.items():
        sector = sectors.get(ticker) or "Unknown"
        totals[sector] = totals.get(sector, 0.0) + weight * 100
    return totals


def factor_exposure(weights: Dict[str, float], scores: Dict[str, Dict[str, Optional[float]]]) -> Dict[str, float]:
    """Average factor z-score of the long book, weighted by position size. A
    ticker with no score for a factor is left out of that factor's average."""
    factors = sorted({name for by_factor in scores.values() for name in by_factor})
    exposure = {}
    for factor in factors:
        scored = {t: scores[t][factor] for t in weights if scores.get(t, {}).get(factor) is not None}
        total = sum(weights[t] for t in scored)
        if total > 0:
            exposure[factor] = float(sum(weights[t] * z for t, z in scored.items()) / total)
    return exposure


def correlated_clusters(returns: pd.DataFrame, weights: Dict[str, float], threshold: float) -> List[dict]:
    """Groups of holdings linked by a pairwise correlation above threshold,
    largest share of NAV first. A and C can share a group through B."""
    tickers = usable_tickers(returns, weights)
    correlation = returns[tickers].corr(min_periods=MIN_OBSERVATIONS)
    unvisited, clusters = set(tickers), []
    for start in tickers:
        if start not in unvisited:
            continue
        unvisited.remove(start)
        group, queue = [start], [start]
        while queue:
            current = queue.pop()
            linked = [t for t in unvisited if correlation.at[current, t] > threshold]
            unvisited.difference_update(linked)
            group += linked
            queue += linked
        if len(group) > 1:
            clusters.append({
                "tickers": sorted(group),
                "weight_pct": float(sum(weights[t] for t in group) * 100),
            })
    return sorted(clusters, key=lambda c: -c["weight_pct"])
