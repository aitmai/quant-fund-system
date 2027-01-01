"""Read market data once, simulate locally and commit results as one unit."""
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd
from psycopg2.errors import UniqueViolation
from psycopg2.extras import Json, RealDictCursor, execute_values

from src.backtest import InputError
from src.backtest.engine import simulate, strategy_fields
from src.scoring.market import load_market
from src.scoring.point_in_time import (
    HORIZON, MIN_MONTHS, MODEL_VERSION, WINDOW_MONTHS, rank_history, validate_cutoffs,
)
from src.scoring.monthly_features import FEATURE_COLUMNS


def create_strategy(conn, form, *, edit_id=None):
    fields = strategy_fields(form)
    fields["id"] = edit_id or "st-" + uuid4().hex[:12]
    try:
        with conn, conn.cursor() as cur:
            if edit_id:
                cur.execute("""
                    UPDATE backtest_strategies SET name=%(name)s, description_zh=%(description_zh)s,
                        description_en=%(description_en)s, pick_rank=%(pick_rank)s,
                        allocation_pct=%(allocation_pct)s, min_probability_pct=%(min_probability_pct)s,
                        trend_filter=%(trend_filter)s, signal_rule=%(signal_rule)s,
                        entry_time=%(entry_time)s, holding_days=%(holding_days)s, exit_time=%(exit_time)s
                    WHERE id=%(id)s
                """, fields)
                if cur.rowcount != 1:
                    raise InputError("This strategy cannot be edited.")
            else:
                cur.execute("""
                    INSERT INTO backtest_strategies
                        (id, name, description_zh, description_en, pick_rank, allocation_pct, min_probability_pct,
                         trend_filter, signal_rule, entry_time, holding_days, exit_time)
                    VALUES (%(id)s, %(name)s, %(description_zh)s, %(description_en)s, %(pick_rank)s,
                            %(allocation_pct)s, %(min_probability_pct)s, %(trend_filter)s,
                            %(signal_rule)s, %(entry_time)s, %(holding_days)s, %(exit_time)s)
                """, fields)
    except UniqueViolation:
        raise InputError("That strategy name is already in use.") from None
    return fields["id"]


def _ranked_picks(signals, rank):
    validate_cutoffs(signals)
    ranked = signals[signals.pick_rank.notna()]
    return {r.day.date(): (r.ticker, r.probability, r.above_ma20)
            for r in ranked[ranked.pick_rank == rank].itertuples()}


def execute(conn, settings):
    started = datetime.now(timezone.utc)
    backtest_id = "bt-" + uuid4().hex[:12]
    with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cur.execute("SELECT * FROM backtest_strategies WHERE id=%s", (settings.strategy_id,))
        strategy = cur.fetchone()
        if not strategy:
            raise InputError("Select a strategy first.")
        market = load_market(cur, settings.start, settings.end, price_only=settings.price_only, backtest=True)
    calendar, offset = market.calendar, market.offset
    days = list(calendar[offset - 1:].date)
    # A confirmed rank also needs the session just before the first signal.
    extra = calendar[offset - 2] if strategy["signal_rule"] == "confirmed_ml" and offset > 1 else None
    signals = rank_history(market.bars, market.filings, calendar, extra if extra is not None else calendar[offset - 1],
                           settings.price_only)
    if not signals.loc[(signals.day >= calendar[offset - 1]) & (signals.day < calendar[-1]), "probability"].notna().any():
        raise InputError("No usable ranking. Allow at least 12 mature training months, price history and sector peers.")
    prices = {(r.day.date(), r.ticker): (r.open, r.close) for r in signals.itertuples()}
    volumes = {(r.day.date(), r.ticker): int(r.volume) for r in signals.itertuples() if pd.notna(r.volume)}
    picks = _ranked_picks(signals, strategy["pick_rank"])
    ledger, summary = simulate(days, picks, prices, strategy, settings, volumes=volumes,
                               previous_session=extra.date() if extra is not None else None)
    config = dict(
        name=strategy["name"], description_zh=strategy["description_zh"] or strategy["description"],
        description_en=strategy["description_en"] or strategy["description"], pick_rank=strategy["pick_rank"],
        signal_rule=strategy["signal_rule"], entry_time=strategy["entry_time"],
        holding_days=strategy["holding_days"], exit_time=strategy["exit_time"],
        allocation_pct=float(strategy["allocation_pct"]), min_probability_pct=float(strategy["min_probability_pct"]),
        trend_filter=strategy["trend_filter"], capital=float(settings.capital),
        fee_bps=float(settings.fee_bps), slippage_bps=float(settings.slippage_bps),
        price_only=settings.price_only, horizon=HORIZON, window=WINDOW_MONTHS, min_months=MIN_MONTHS,
        sell_fee_bps=float(settings.sell_fee_bps), minimum_fee=float(settings.minimum_fee),
        volume_pct=float(settings.volume_pct), sectors=market.sectors, tickers=list(market.sectors),
        quality=market.quality,
    )
    with conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO backtest_runs
                (backtest_id, strategy_id, run_name, start_date, end_date, model_version,
                 config_snapshot, status, progress_pct, current_sim_date, started_at, completed_at, summary)
            VALUES (%s,%s,%s,%s,%s,%s,%s,'complete',100,%s,%s,now(),%s)
        """, (backtest_id, strategy["id"], settings.name or strategy["name"], settings.start,
              settings.end, MODEL_VERSION, Json(config), days[-1], started, Json(summary)))
        _save_signals(cur, backtest_id, signals)
        _save_ledger(cur, backtest_id, ledger, summary)
    return backtest_id


def _save_signals(cur, run_id, signals):
    def values():
        for r in signals.itertuples():
            yield (run_id, r.day.date(), r.ticker, r.open, r.close,
                   *(None if pd.isna(getattr(r, k)) else float(getattr(r, k)) for k in FEATURE_COLUMNS),
                   None if pd.isna(r.probability) else float(r.probability),
                   None if pd.isna(r.pick_rank) else int(r.pick_rank),
                   None if pd.isna(r.label_end) else r.label_end.date(), r.model_ref, bool(r.above_ma20))

    execute_values(cur, """
        INSERT INTO backtest_daily_signals
            (backtest_id, session_date, ticker, open_price, close_price, momentum_z, quality_z,
             value_z, lowvol_z, probability, pick_rank, label_end, model_ref, above_ma20)
        VALUES %s
    """, values(), page_size=1000)


def _save_ledger(cur, run_id, ledger, summary):
    execute_values(cur, """
        INSERT INTO backtest_portfolio_snapshots
            (backtest_id, sim_date, signal_date, signal_ticker, signal_probability, skip_reason,
             total_nav, long_sleeve_value, hedge_sleeve_value, daily_return_pct, cumulative_return_pct,
             held_ticker, held_qty)
        VALUES %s
    """, [(run_id, d["day"], d["signal_date"], d["ticker"], d["probability"], d["reason"],
           d["nav"], d["market_value"], 0, d["daily"], d["cumulative"], d["held_ticker"], d["held_qty"]) for d in ledger])
    trades = []
    for d in ledger:
        for side, event, position, price, cost, reference in d["fills"]:
            trades.append((run_id, f"{d['day']}-{side}", d["day"], position.ticker, side, "long",
                           position.shares, price, price * position.shares, cost, position.entry_date,
                           position.signal_date, event, reference, abs(price - reference) * position.shares,
                           position.requested if side == "buy" else position.shares))
    if trades:
        execute_values(cur, """
            INSERT INTO backtest_trades
                (backtest_id, trade_id, sim_date, ticker, side, sleeve, quantity, price,
                 dollar_amount, transaction_cost,
                 entry_date, signal_date, execution_time, reference_price, slippage_cost, requested_qty) VALUES %s
        """, trades)
    cur.execute("INSERT INTO backtest_metrics (backtest_id, max_drawdown, win_rate) VALUES (%s,%s,%s)",
                (run_id, summary["drawdown"], summary["win_rate"]))
