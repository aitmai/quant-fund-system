"""Persist one shared point-in-time factor snapshot with coverage diagnostics."""
import pandas as pd
from psycopg2.extras import RealDictCursor

from src.scoring.market import closed_session, load_market
from src.scoring.monthly_features import FEATURE_COLUMNS
from src.scoring.point_in_time import daily_factors
from src.scoring.momentum_lowvol import LOWVOL_WINDOW_TRADING_DAYS, MOMENTUM_LOOKBACK_TRADING_DAYS


def snapshot(frame, tickers, day):
    """Keep the entire active universe visible, including symbols with no valid bar."""
    data = frame.loc[frame.day == pd.Timestamp(day)].set_index("ticker")
    for ticker in tickers:
        values = data.loc[ticker] if ticker in data.index else {}
        yield (ticker, day, *(None if pd.isna(values.get(k)) else float(values[k]) for k in FEATURE_COLUMNS))


def run(conn, job=None, score_date=None) -> dict:
    day = closed_session(score_date)
    run_type = job.run_type if job else "manual"
    run_id = job.run_id if job else f"factor_scoring-manual-{day}"
    with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cur.execute("SELECT EXISTS (SELECT FROM universe WHERE is_active) AS active")
        if not cur.fetchone()["active"]:
            return {"total_active": 0, "scored": 0}
        market = load_market(cur, day, day)
        factors, px = daily_factors(market.bars, market.filings, market.calendar)
        rows = list(snapshot(factors, market.sectors, day))
        save_factors(cur, rows, run_type, run_id)
    history = px.notna().sum().reindex(market.sectors, fill_value=0)
    populated = [{r[0] for r in rows if r[i] is not None} for i in range(2, 6)]
    summary = _build_diagnostic_summary(
        len(rows), populated[0], populated[3], populated[1], populated[2],
        history[history <= MOMENTUM_LOOKBACK_TRADING_DAYS], history[history <= LOWVOL_WINDOW_TRADING_DAYS],
    )
    _print_diagnostics(summary)
    if job:
        job.note(f"{day}: scored={summary['scored_at_least_one']}/{len(rows)}")
    return summary


def save_factors(cur, rows, run_type, run_id):
    cur.executemany(
        """
        INSERT INTO factor_scores
            (ticker, score_date, momentum_z, quality_z, value_z, lowvol_z, run_type, run_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ticker, score_date, run_id) DO UPDATE SET
            momentum_z = EXCLUDED.momentum_z, quality_z = EXCLUDED.quality_z,
            value_z = EXCLUDED.value_z, lowvol_z = EXCLUDED.lowvol_z
        """,
        [(*row, run_type, run_id) for row in rows],
    )


def _build_diagnostic_summary(total_active, momentum_z, lowvol_z, quality_z, value_z, momentum_skipped, lowvol_skipped) -> dict:
    scored_at_least_one = len(
        set(momentum_z) | set(lowvol_z) | set(quality_z) | set(value_z)
    )
    return {
        "total_active": total_active,
        "scored_at_least_one": scored_at_least_one,
        "momentum": {
            "populated": len(momentum_z),
            "missing": total_active - len(momentum_z),
            "insufficient_history": len(momentum_skipped),
        },
        "lowvol": {
            "populated": len(lowvol_z),
            "missing": total_active - len(lowvol_z),
            "insufficient_history": len(lowvol_skipped),
        },
        "quality": {
            "populated": len(quality_z),
            "missing": total_active - len(quality_z),
        },
        "value": {
            "populated": len(value_z),
            "missing": total_active - len(value_z),
        },
    }


def _print_diagnostics(summary: dict):
    total = summary["total_active"]
    print(f"Factor scoring: {total} active tickers")
    for factor in ("momentum", "lowvol", "quality", "value"):
        s = summary[factor]
        extra = f" ({s['insufficient_history']} due to insufficient price history)" if "insufficient_history" in s else ""
        print(f"  {factor}: {s['populated']}/{total} scored, {s['missing']}/{total} missing{extra}")
