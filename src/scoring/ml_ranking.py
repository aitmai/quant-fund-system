"""Publish a ranked session and the exact factor snapshot used for that run."""
from dataclasses import dataclass
from datetime import date

from psycopg2.extras import Json, RealDictCursor

from src.backtest import InputError
from src.job_run import JobRun
from src.scoring.momentum_lowvol import LOWVOL_WINDOW_TRADING_DAYS
from src.scoring.market import closed_session, load_market
from src.scoring.point_in_time import rank_history
from src.scoring.run_factor_scoring import save_factors, snapshot


class RankingUnavailable(InputError):
    """A prerequisite failed before any ranking could be published."""


@dataclass
class RankingResult:
    model_version: str
    feature_month: date
    scores: list[tuple[str, float]]
    score_date: date
    label_end: date


def run(conn, score_date: date | None, *, run_type: str, triggered_by: str | None) -> RankingResult:
    with JobRun(conn, stage="ml_ranking", run_type=run_type, triggered_by=triggered_by) as job:
        try:
            day = closed_session(score_date)
            with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                market = load_market(cur, day, day)
            signals = rank_history(market.bars, market.filings, market.calendar, market.calendar[-1])
        except InputError as exc:
            raise RankingUnavailable(str(exc)) from exc
        ranked = signals[signals.pick_rank.notna()].sort_values("pick_rank")
        if ranked.empty:
            raise RankingUnavailable("No usable ranking. Allow at least 12 mature training months, price history and sector peers.")
        model = ranked.iloc[0].model_ref
        cutoff = ranked.iloc[0].label_end.date()
        weights = Json(signals.attrs["weights"][model])
        scores = [(r.ticker, r.probability) for r in ranked.itertuples()]
        info = dict(market.quality, tickers=len(market.sectors),
                    excluded=exclusions(market, ranked))
        # One transaction and one run_id for the inputs, predictions and audit.
        # Keep previous runs so an interrupted retry cannot erase an earlier result.
        with conn, conn.cursor() as cur:
            save_factors(cur, snapshot(signals, market.sectors, day), run_type, job.run_id)
            cur.executemany("""
                INSERT INTO ml_rankings
                    (ticker, score_date, p_outperform, model_version, feature_importance, run_type, run_id,
                     pick_rank, label_end, available)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, [(r.ticker, day, r.probability, model, weights, run_type, job.run_id,
                   int(r.pick_rank), cutoff, int(r.available)) for r in ranked.itertuples()])
            cur.execute("UPDATE job_runs SET scoring_info=%s WHERE run_id=%s", (Json(info), job.run_id))
        job.note(f"{day}: scored={len(scores)}/{len(market.sectors)}, model={model}, label_end={cutoff}")
        return RankingResult(model, day.replace(day=1), scores, day, cutoff)


def exclusions(market, ranked):
    """Explain why a symbol has no probability, without filling missing signals."""
    counts = market.bars.loc[market.bars.adjusted.notna()].groupby("ticker").size()
    quoted = set(market.bars.loc[(market.bars.day == market.calendar[-1]) &
                                 market.bars.adjusted.notna(), "ticker"])
    sectors = list(market.sectors.values())
    missing = {}
    for ticker in sorted(set(market.sectors) - set(ranked.ticker)):
        if ticker not in quoted:
            reason = "Missing close"
        elif sectors.count(market.sectors[ticker]) < 2:
            reason = "No sector peers"
        elif counts.get(ticker, 0) <= LOWVOL_WINDOW_TRADING_DAYS:
            reason = "Short price history and no usable fundamentals"
        else:
            reason = "No eligible factor"
        missing[ticker] = reason
    return missing
