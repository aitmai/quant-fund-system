"""Read-only comparison of Stage 3 rankings. No portfolio or trading decisions."""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from itertools import groupby, pairwise
from math import isfinite
from zoneinfo import ZoneInfo

TOP = 10
STALE_DAYS = 4


@dataclass
class Ranking:
    day: date | None = None
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, Decimal] = field(default_factory=dict)
    model: str | None = None

    @property
    def leaders(self):
        return list(self.ranks)[:TOP]


def get_signals(conn):
    today = datetime.now(ZoneInfo("America/New_York")).date()
    # Today's ranker replaces the whole day atomically. Older datasets can
    # have several runs per date. Never combine their tickers or scores.
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH snapshots AS (
                SELECT DISTINCT ON (r.score_date) r.score_date, r.run_id
                FROM (SELECT DISTINCT score_date, run_id FROM ml_rankings
                      WHERE score_date <= %s) r
                JOIN job_runs j USING (run_id)
                WHERE j.stage = 'ml_ranking' AND j.status = 'complete'
                ORDER BY r.score_date DESC, j.start_time DESC NULLS LAST, r.run_id DESC
                LIMIT 5
            )
            SELECT score_date, ticker, p_outperform, model_version
            FROM ml_rankings JOIN snapshots USING (score_date, run_id)
            ORDER BY score_date DESC, p_outperform DESC NULLS LAST, ticker COLLATE "C"
        """,
            (today,),
        )
        return _compare(cur.fetchall(), today)


def _ranking(day, records, warnings):
    """Keep SQL ordering and decimal precision. Never promote an invalid score."""
    result = Ranking(day)
    versions = set()
    for row in records:
        score = row["p_outperform"]
        if score is None or not isfinite(score) or not 0 <= score <= 1:
            warnings.add("Missing or invalid probabilities were excluded.")
            continue
        ticker = row["ticker"]
        result.scores[ticker] = score
        result.ranks[ticker] = len(result.ranks) + 1
        versions.add((row["model_version"] or "").strip() or None)

    result.model = versions.pop() if len(versions) == 1 else None
    scores = list(result.scores.values())
    if len(scores) > TOP and scores[TOP - 1] == scores[TOP]:
        warnings.add(f"{day}: tie at rank 10 resolved by ticker order.")
    if len(scores) < TOP:
        warnings.add("Fewer than ten valid scores on at least one date.")
    return result


def _peer_changes(current, previous):
    """Compare the same stocks in both rankings before truncating to the top ten."""
    shared = current.keys() & previous.keys()
    before = [ticker for ticker in previous if ticker in shared]
    after = [ticker for ticker in current if ticker in shared]
    old_index = {ticker: i for i, ticker in enumerate(before)}
    return {ticker: old_index[ticker] - i for i, ticker in enumerate(after)}


def _movement(ticker, rankings, peer_change):
    current = rankings[0]
    previous = rankings[1] if len(rankings) > 1 else Ranking()
    new = current.ranks.get(ticker)
    old = previous.ranks.get(ticker)
    history = [r.ranks.get(ticker) for r in rankings]
    change = old - new if old and new else None
    score_delta = None
    if change is not None and current.model and current.model == previous.model:
        score_delta = (current.scores[ticker] - previous.scores[ticker]) * 100

    # Membership can change even when a stock is missing a numeric rank.
    in_top = new is not None and new <= TOP
    was_top = old is not None and old <= TOP
    membership = None
    if current.ranks and previous.ranks and in_top != was_top:
        membership = "in" if in_top else "out"
    status = {"in": "entered", "out": "exited", None: "retained"}[membership]
    return {
        "ticker": ticker,
        "current_rank": new,
        "previous_rank": old,
        "change": change,
        "peer_change": peer_change,
        "coverage_change": change - peer_change if change is not None else None,
        "score_delta": score_delta,
        "score": current.scores.get(ticker),
        "status": status if change is not None else "unavailable",
        "membership": membership,
        "in_top": in_top,
        "history": history,
        "appearances": sum(rank is not None and rank <= TOP for rank in history),
        "observations": sum(rank is not None for rank in history),
    }


def _compare(records, today):
    """Input is ordered newest first, then highest probability, then ticker."""
    warnings = set()
    rankings = [
        _ranking(day, group, warnings)
        for day, group in groupby(records, key=lambda row: row["score_date"])
    ]
    current = rankings[0] if rankings else Ranking()
    previous = rankings[1] if len(rankings) > 1 else Ranking()
    dates = [r.day for r in rankings]
    models = {r.model for r in rankings}
    if current.day and (today - current.day).days > STALE_DAYS:
        warnings.add("Latest ranking is more than four calendar days old.")
    if any((a - b).days > STALE_DAYS for a, b in pairwise(dates)):
        warnings.add("There is a gap of more than four calendar days between rankings.")
    if None in models:
        warnings.add("Some rankings have missing or mixed model versions.")
    if len(models - {None}) > 1:
        warnings.add("Model versions changed. Rank moves may reflect a model change.")

    latest, prior = current.leaders, previous.leaders
    retained = len(set(latest).intersection(prior))
    comparable = bool(latest and prior)
    peers = _peer_changes(current.ranks, previous.ranks)
    tickers = dict.fromkeys(latest + prior)
    if comparable and any(t not in peers for t in tickers):
        warnings.add("List changes include stocks without a score on both dates.")

    return {
        "dates": dates,
        "current_date": current.day,
        "previous_date": previous.day,
        "current_model": current.model,
        "previous_model": previous.model,
        "current_count": len(current.ranks),
        "previous_count": len(previous.ranks),
        "shared": len(peers),
        "added": len(current.ranks) - len(peers),
        "removed": len(previous.ranks) - len(peers),
        "entrants": len(latest) - retained if comparable else None,
        "exits": len(prior) - retained if comparable else None,
        "retention": 100 * retained / len(prior) if comparable else None,
        "warnings": sorted(warnings),
        "rows": [_movement(t, rankings, peers.get(t)) for t in tickers],
    }
