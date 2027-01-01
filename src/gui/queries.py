"""
All GUI database queries, organized by screen (matches DESIGN.md §11's
11.1-11.9 numbering). Kept separate from routes.py so a route handler
never contains raw SQL — makes it obvious at a glance which queries exist
and which tables each screen actually touches.

Every function takes an open `conn` and returns plain dicts/lists —
psycopg2's RealDictCursor (set up in db.py) does the dict conversion, so
nothing here needs to know about cursor mechanics.

Tables that no phase has populated yet (positions, trades, exit_signals,
vol_hedge_state, backtest_runs, ...) are queried for real, the same as
everything else — they just currently return empty results. That's the
honest state of the system today, not a placeholder.
"""

from datetime import date, timedelta

from src.scoring.market import closed_session

# Pipeline stages, in Stage order, mapped to the exact job_runs.stage
# value each cron script writes (confirmed against scripts/run_*.py —
# see JobRun(conn, stage="...") calls). Stages without a run show as idle.
PIPELINE_STAGES = [
    ("universe_sync", "Stage 1 · Universe Sync"),
    ("ingestion_price", "Stage 1 · Price Ingestion"),
    ("ingestion_fundamentals", "Stage 1 · Fundamentals Ingestion"),
    ("factor_scoring", "Stage 2 · Factor Scoring"),
    ("ml_ranking", "Stage 3 · ML Ranking"),
    ("correlation_filter", "Stage 4 · Correlation Filter"),
    ("risk_sizing", "Stage 5 · Risk Sizing"),
    ("portfolio_risk", "Stage 6 · Portfolio Risk"),
]

TRAILING_HORIZONS = [
    ("1 month", 30),
    ("3 months", 91),
    ("6 months", 182),
    ("1 year", 365),
    ("5 years", 365 * 5),
    ("10 years", 365 * 10),
    ("20 years", 365 * 20),
]


# ---------------------------------------------------------------- 11.1 Dashboard

def get_fund_metadata(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM fund_metadata WHERE id = 1")
        return cur.fetchone()


def get_latest_portfolio_snapshot(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY snapshot_date DESC LIMIT 1"
        )
        return cur.fetchone()


def get_pipeline_stage_status(conn):
    """Most recent job_runs row per known stage, for the Dashboard's
    pipeline-chain visualization and status row. A stage with no rows at
    all means its phase hasn't been built yet — 'idle', not 'failed'.

    Excludes triggered_by='backfill' rows: Phase 3's retroactive backfill
    (scripts/backfill_factor_scores.py) logs under stage='factor_scoring',
    the same stage real weekly cron uses. Backfill runs happen with
    today's wall-clock timestamps, so without this filter a multi-day
    backfill would become the 'most recent' factor_scoring row and this
    screen would silently stop reflecting real cron health — exactly the
    signal DESIGN.md's full-week-of-cron checkpoint depends on."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (stage) stage, run_type, triggered_by,
                   start_time, end_time, status, error_message
            FROM job_runs
            WHERE triggered_by != 'backfill'
            ORDER BY stage, start_time DESC
            """
        )
        by_stage = {row["stage"]: row for row in cur.fetchall()}

    results = []
    for stage_key, label in PIPELINE_STAGES:
        row = by_stage.get(stage_key)
        if row is None:
            results.append({"stage": stage_key, "label": label, "status": "idle", "row": None})
        else:
            results.append({"stage": stage_key, "label": label, "status": row["status"], "row": row})
    return results


def get_todays_pick(conn):
    # Scoped to the single most recent completed risk_sizing run for the
    # latest trade_date — daily_picks has no run-level dedup (same class
    # of bug found and fixed in scripts/run_risk_sizing_cron.py's own
    # read of correlation_filtered_shortlist, 2026-07-15): re-running
    # Stage 5 more than once for the same trade_date accumulates a NEW
    # set of rows rather than replacing the old ones, so an unscoped
    # query here would show duplicate/stale picks after any rerun.
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH latest_run AS (
                SELECT dp.run_id
                FROM daily_picks dp
                JOIN job_runs j ON j.run_id = dp.run_id
                WHERE dp.trade_date = (SELECT MAX(trade_date) FROM daily_picks)
                ORDER BY j.start_time DESC
                LIMIT 1
            )
            SELECT * FROM daily_picks
            WHERE trade_date = (SELECT MAX(trade_date) FROM daily_picks)
                  AND run_id = (SELECT run_id FROM latest_run)
            ORDER BY dollar_allocated DESC NULLS LAST
            """
        )
        return cur.fetchall()


def get_latest_portfolio_risk_snapshot(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM portfolio_risk_snapshots ORDER BY snapshot_date DESC LIMIT 1"
        )
        return cur.fetchone()


# ---------------------------------------------------------------- 11.2 Returns

def get_trailing_returns(conn):
    """Portfolio vs S&P 500 return over each trailing horizon. A horizon
    beyond the fund's actual track record renders 'Insufficient history'
    rather than a fabricated number (DESIGN.md §11.2) — determined here by
    checking whether a snapshot actually exists on/before that horizon's
    start date, not just by whether the query returns a row."""
    with conn.cursor() as cur:
        cur.execute("SELECT MIN(snapshot_date) AS earliest FROM portfolio_snapshots")
        earliest_row = cur.fetchone()
        earliest = earliest_row["earliest"] if earliest_row else None

        cur.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY snapshot_date DESC LIMIT 1"
        )
        latest = cur.fetchone()

    results = []
    today = date.today()
    for label, days in TRAILING_HORIZONS:
        horizon_start = today - timedelta(days=days)
        has_history = earliest is not None and earliest <= horizon_start
        results.append({
            "label": label,
            "has_history": has_history,
            "portfolio_return_pct": latest["cumulative_return_pct"] if (has_history and latest) else None,
            # Benchmark comparison needs its own S&P 500 series, not yet
            # ingested anywhere in this schema — left None deliberately
            # rather than silently omitted, so the template can say so.
            "benchmark_return_pct": None,
        })
    return results


# ---------------------------------------------------------------- 11.3 Universe & Ingestion

def get_ingestion_progress(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT ic.data_type, ic.daily_budget,
                   COUNT(u.ticker) FILTER (WHERE ist.fetch_status = 'complete' AND
                       (ic.data_type <> 'price' OR EXISTS (
                           SELECT 1 FROM price_history p WHERE p.ticker = u.ticker AND p.date = %s
                             AND p.close > 0 AND p.close < 'Infinity'::numeric
                             AND (p.volume IS NULL OR p.volume > 0)
                       ))) AS complete_count,
                   COUNT(u.ticker) AS total_count
            FROM ingestion_config ic
            LEFT JOIN universe u ON u.is_active
            LEFT JOIN ingestion_state ist ON ist.data_type = ic.data_type AND ist.ticker = u.ticker
            GROUP BY ic.data_type, ic.daily_budget
            ORDER BY ic.data_type
            """, (closed_session(),)
        )
        rows = cur.fetchall()

    results = []
    for row in rows:
        remaining = max(row["total_count"] - row["complete_count"], 0)
        days_remaining = None
        if row["daily_budget"] and row["daily_budget"] > 0:
            days_remaining = -(-remaining // row["daily_budget"])  # ceiling division
        results.append({**row, "remaining": remaining, "days_remaining": days_remaining})
    return results


def get_universe(conn, sector=None, active_only=True):
    query = "SELECT * FROM universe WHERE TRUE"
    params = []
    if active_only:
        query += " AND is_active = TRUE"
    if sector:
        query += " AND sector = %s"
        params.append(sector)
    query += " ORDER BY market_cap DESC NULLS LAST LIMIT 500"
    with conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def get_universe_sectors(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT sector FROM universe WHERE sector IS NOT NULL ORDER BY sector"
        )
        return [row["sector"] for row in cur.fetchall()]


def get_recent_universe_changes(conn, limit=25):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM universe_changes ORDER BY change_date DESC LIMIT %s", (limit,)
        )
        return cur.fetchall()


def add_manual_ticker(conn, ticker, company_name, sector):
    ticker = ticker.strip().upper()
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO universe (ticker, company_name, sector, source, is_active)
            VALUES (%s, %s, %s, 'manual', TRUE)
            ON CONFLICT (ticker) DO UPDATE SET
                company_name = COALESCE(EXCLUDED.company_name, universe.company_name),
                sector = COALESCE(EXCLUDED.sector, universe.sector),
                is_active = TRUE
            """,
            (ticker, (company_name or "").strip() or None, (sector or "").strip() or None),
        )
        cur.execute(
            """
            INSERT INTO universe_changes (ticker, change_type, change_date, source_index, detected_by, reason)
            VALUES (%s, 'added', CURRENT_DATE, 'manual', 'manual', 'Added via GUI')
            """,
            (ticker,),
        )
    conn.commit()


def _queue_ingestion(conn, ticker, data_type, *, refresh):
    """A new symbol may have no ingestion_state until its first scheduled job."""
    with conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO ingestion_state (ticker, data_type, priority_rank)
            SELECT u.ticker, ic.data_type, 0 FROM universe u CROSS JOIN ingestion_config ic
            WHERE u.is_active AND u.ticker = %s AND ic.data_type = %s
            ON CONFLICT (ticker, data_type) DO UPDATE SET
                priority_rank = 0,
                fetch_status = CASE WHEN %s THEN 'pending' ELSE ingestion_state.fetch_status END,
                retry_count = CASE WHEN %s THEN 0 ELSE ingestion_state.retry_count END
        """, (ticker.strip().upper(), data_type, refresh, refresh))


def prioritize_ticker(conn, ticker, data_type):
    _queue_ingestion(conn, ticker, data_type, refresh=False)


def force_refresh_ticker(conn, ticker, data_type):
    _queue_ingestion(conn, ticker, data_type, refresh=True)


# ---------------------------------------------------------------- 11.4 Pipeline Runner

def get_pipeline_runs(conn, stage=None, run_type=None, limit=50):
    query = "SELECT * FROM job_runs WHERE TRUE"
    params = []
    if stage:
        query += " AND stage = %s"
        params.append(stage)
    if run_type:
        query += " AND run_type = %s"
        params.append(run_type)
    query += " ORDER BY start_time DESC LIMIT %s"
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def get_latest_ml_rankings(conn):
    """Prefer audited runs over pre-migration scores, including old holiday rows."""
    with conn.cursor() as cur:
        cur.execute("""
            WITH latest AS (
                SELECT r.run_id, r.score_date, j.scoring_info
                FROM ml_rankings r JOIN job_runs j USING (run_id)
                WHERE j.status = 'complete'
                ORDER BY (r.label_end IS NOT NULL) DESC, r.score_date DESC, j.start_time DESC, r.run_id DESC
                LIMIT 1
            )
            SELECT COALESCE(r.pick_rank, ROW_NUMBER() OVER (ORDER BY r.p_outperform DESC, r.ticker)) AS rank,
                   r.ticker, r.score_date, r.model_version, r.p_outperform, r.available,
                   r.label_end, l.scoring_info
            FROM ml_rankings r JOIN latest l USING (run_id, score_date)
            ORDER BY rank, r.ticker
        """)
        return cur.fetchall()


def get_latest_factor_scores(conn, limit=25):
    """Never combine symbols from different runs or show a failed publication."""
    with conn.cursor() as cur:
        cur.execute("""
            WITH latest AS (
                SELECT fs.run_id, fs.score_date
                FROM factor_scores fs JOIN job_runs j USING (run_id)
                WHERE j.status = 'complete'
                ORDER BY fs.score_date DESC, j.start_time DESC, fs.run_id DESC LIMIT 1
            )
            SELECT ticker, score_date, momentum_z, quality_z, value_z, lowvol_z, decile_rank
            FROM factor_scores JOIN latest USING (run_id, score_date)
            ORDER BY momentum_z DESC NULLS LAST, ticker LIMIT %s
        """, (limit,))
        return cur.fetchall()


# ---------------------------------------------------------------- 11.5 Positions & Trades

def get_positions(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM positions ORDER BY market_value DESC NULLS LAST")
        return cur.fetchall()


def get_trades(conn, sleeve=None, side=None, limit=100):
    query = "SELECT * FROM trades WHERE TRUE"
    params = []
    if sleeve:
        query += " AND sleeve = %s"
        params.append(sleeve)
    if side:
        query += " AND side = %s"
        params.append(side)
    query += " ORDER BY trade_date DESC LIMIT %s"
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def get_upcoming_picks(conn):
    """The latest trade_date's daily_picks, scoped to only the most
    recent completed risk_sizing run for that date (same run-scoping
    fix as get_todays_pick — see that function's comment for why this
    matters). This is what the Positions tab's "Tomorrow's Picks" card
    reads — the actual output of the full Stage 2->3->4->5 pipeline,
    not yet executed."""
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH latest_run AS (
                SELECT dp.run_id
                FROM daily_picks dp
                JOIN job_runs j ON j.run_id = dp.run_id
                WHERE dp.trade_date = (SELECT MAX(trade_date) FROM daily_picks)
                ORDER BY j.start_time DESC
                LIMIT 1
            )
            SELECT * FROM daily_picks
            WHERE trade_date = (SELECT MAX(trade_date) FROM daily_picks)
                  AND run_id = (SELECT run_id FROM latest_run)
            ORDER BY dollar_allocated DESC NULLS LAST
            """
        )
        return cur.fetchall()


def get_signal_vs_execution(conn, limit=50):
    """daily_picks alongside trades for the same ticker/date, surfacing
    slippage between what the model recommended and what was executed.

    Scoped to only the most recent completed risk_sizing run PER
    trade_date — daily_picks has no run-level dedup (same class of bug
    found in Stage 4/5's own reads and get_todays_pick — see those for
    the full story). Found here live (2026-07-15): the user manually
    triggered the pipeline more than once for the same trade_date while
    testing, and this table showed every ticker duplicated once per
    run, all correctly-looking "pending" rows, because nothing here
    scoped to a single run. Unlike get_todays_pick (which only ever
    needs "the single latest trade_date"), this table spans MANY
    historical trade_dates at once, so the fix needs a per-date window
    function rather than one shared "latest run" subquery."""
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH latest_run_per_date AS (
                SELECT dp.trade_date, dp.run_id,
                       ROW_NUMBER() OVER (PARTITION BY dp.trade_date ORDER BY j.start_time DESC) AS rn
                FROM (SELECT DISTINCT trade_date, run_id FROM daily_picks) dp
                JOIN job_runs j ON j.run_id = dp.run_id
            )
            SELECT dp.ticker, dp.trade_date, dp.dollar_allocated AS signaled_dollars,
                   dp.executed, t.dollar_amount AS executed_dollars, t.price AS executed_price
            FROM daily_picks dp
            JOIN latest_run_per_date lr ON lr.trade_date = dp.trade_date AND lr.run_id = dp.run_id AND lr.rn = 1
            LEFT JOIN trades t ON t.ticker = dp.ticker AND t.trade_date = dp.trade_date
            ORDER BY dp.trade_date DESC
            LIMIT %s
            """,
            (limit,),
        )
        return cur.fetchall()


# ---------------------------------------------------------------- 11.6 Exit Signals

def get_exit_signals(conn):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM exit_signals ORDER BY signal_date DESC, unrealized_pnl_pct ASC"
        )
        return cur.fetchall()


def get_exit_rules_config(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM exit_rules_config ORDER BY rule_type")
        return cur.fetchall()


# ---------------------------------------------------------------- 11.7 Hedge Sleeve

def get_latest_hedge_state(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM vol_hedge_state ORDER BY date DESC LIMIT 1")
        return cur.fetchone()


def get_hedge_history(conn, limit=90):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT date, implied_vol, realized_vol, garch_forecast, term_structure_signal
            FROM vol_hedge_state ORDER BY date DESC LIMIT %s
            """,
            (limit,),
        )
        return list(reversed(cur.fetchall()))


# ---------------------------------------------------------------- 11.8 Portfolio Risk

def get_portfolio_risk_history(conn, limit=90):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT snapshot_date, portfolio_vol, portfolio_beta, sector_concentration, factor_exposure
            FROM portfolio_risk_snapshots ORDER BY snapshot_date DESC LIMIT %s
            """,
            (limit,),
        )
        return list(reversed(cur.fetchall()))


# ---------------------------------------------------------------- 11.9 Backtest Runner

def get_backtest_runs(conn, limit=25):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM backtest_runs ORDER BY started_at DESC NULLS LAST LIMIT %s",
            (limit,),
        )
        return cur.fetchall()


def get_backtest_segments(conn, backtest_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM backtest_segments WHERE backtest_id = %s ORDER BY segment_index",
            (backtest_id,),
        )
        return cur.fetchall()


def get_backtest_experiment_log(conn, limit=25):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM backtest_experiment_log ORDER BY created_at DESC LIMIT %s",
            (limit,),
        )
        return cur.fetchall()


def get_strategies(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT s.*, latest.backtest_id AS latest_run
            FROM backtest_strategies s
            LEFT JOIN (
                SELECT DISTINCT ON (strategy_id) strategy_id, backtest_id
                FROM backtest_runs WHERE summary IS NOT NULL AND status='complete'
                ORDER BY strategy_id, completed_at DESC, backtest_id DESC
            ) latest ON latest.strategy_id=s.id
            ORDER BY s.created_at DESC, s.id
        """)
        return cur.fetchall()


def get_strategy(conn, strategy_id):
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM backtest_strategies WHERE id=%s", (strategy_id,))
        return cur.fetchone()


def get_history_range(conn):
    with conn.cursor() as cur:
        cur.execute("""SELECT MIN(date) AS first, MAX(date) AS last, COUNT(DISTINCT p.ticker) AS tickers
                       FROM price_history p JOIN universe u USING (ticker) WHERE u.is_active""")
        return cur.fetchone()


def get_backtest_result(conn, run_id, signal_day=None):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT * FROM backtest_runs WHERE backtest_id=%s AND summary IS NOT NULL
        """, (run_id,))
        run = cur.fetchone()
        if not run:
            return None
        cur.execute("""
            SELECT p.*, b.ticker AS buy_ticker, s.ticker AS sell_ticker
            FROM backtest_portfolio_snapshots p
            LEFT JOIN backtest_trades b ON b.backtest_id=p.backtest_id AND b.sim_date=p.sim_date AND b.side='buy'
            LEFT JOIN backtest_trades s ON s.backtest_id=p.backtest_id AND s.sim_date=p.sim_date AND s.side='sell'
            WHERE p.backtest_id=%s ORDER BY p.sim_date
        """, (run_id,))
        days = cur.fetchall()
        cur.execute("""
            SELECT b.ticker, b.quantity, b.requested_qty, b.price AS buy, s.price AS sell, sig.label_end,
                   b.reference_price AS buy_reference, s.reference_price AS sell_reference,
                   b.slippage_cost + COALESCE(s.slippage_cost,0) AS slippage,
                   b.sim_date AS entry_date, s.sim_date AS exit_date,
                   COALESCE(b.signal_date,p.signal_date) AS signal_date,
                   COALESCE(b.execution_time,'open') AS entry_time,
                   COALESCE(s.execution_time,'close') AS exit_time,
                   b.transaction_cost + COALESCE(s.transaction_cost,0) AS costs,
                   s.dollar_amount - s.transaction_cost - b.dollar_amount - b.transaction_cost AS pnl
            FROM backtest_trades b
            JOIN backtest_portfolio_snapshots p ON p.backtest_id=b.backtest_id AND p.sim_date=b.sim_date
            LEFT JOIN backtest_daily_signals sig ON sig.backtest_id=b.backtest_id
                 AND sig.session_date=COALESCE(b.signal_date,p.signal_date) AND sig.ticker=b.ticker
            LEFT JOIN backtest_trades s ON s.backtest_id=b.backtest_id AND s.side='sell'
                 AND COALESCE(s.entry_date,s.sim_date)=b.sim_date
            WHERE b.backtest_id=%s AND b.side='buy'
            ORDER BY b.sim_date DESC
        """, (run_id,))
        orders = cur.fetchall()
        signal_day = signal_day or days[-1]["signal_date"]
        cur.execute("""
            SELECT * FROM backtest_daily_signals WHERE backtest_id=%s AND session_date=%s
            ORDER BY pick_rank NULLS LAST, ticker
        """, (run_id, signal_day))
        signals = cur.fetchall()
        # A two-session confirmation also has one signal before the first decision pair.
        cur.execute("SELECT min(session_date) AS first FROM backtest_daily_signals WHERE backtest_id=%s",
                    (run_id,))
        first = cur.fetchone()["first"]
        signal_dates = [days[-1]["sim_date"], *(d["signal_date"] for d in reversed(days))]
        if first and first < signal_dates[-1]:
            signal_dates.append(first)
        return run, days, orders, signal_day, signals, signal_dates
