"""
GUI routes — one view function per screen in DESIGN.md §11's numbering.

Connection lifecycle: one psycopg2 connection per request, opened lazily
via Flask's `g` and closed in teardown_appcontext — the standard Flask
pattern, so every route just calls get_db() without thinking about
connect/close itself.

Write actions are deliberately limited to what's safely supported today:
  - Universe: manual ticker add, force-refresh/prioritize (cheap metadata
    writes only — they influence what the next cron run picks up first,
    they do NOT trigger a fetch inline).
  - Pipeline Runner: synchronous factor scoring and inference with the
    same rolling model used by the historical simulator.
  - Backtests run locally and write only to isolated simulation tables.
Every other button in the wireframe (Approve exit, Hedge actions, Pipeline
config-panel edits) renders per spec but is marked "not yet enabled" in
the template rather than silently doing nothing — see each template's
`{% if not ... %}` disabled-state blocks.
"""

from datetime import date, timedelta
from urllib.parse import unquote, urlsplit

from flask import Blueprint, abort, current_app, flash, g, redirect, render_template, request, url_for

from src.gui import queries
from src.backtest import InputError
from src.backtest.engine import Settings
from src.universe.construct_universe import parse_bare_ticker_list, upload_manual_tickers
from src.gui.db import DatabaseUnavailable, get_db_connection
from src.gui.i18n import LOCALE_COOKIE, SUPPORTED_LOCALES, display_value, format_scoring_summary, translate as _
from src.job_run import JobRun

gui_bp = Blueprint("gui", __name__, template_folder="templates", static_folder="static")

NAV_ITEMS = [
    ("gui.dashboard", "Dashboard"),
    ("gui.returns", "Returns"),
    ("gui.universe", "Universe"),
    ("gui.pipeline", "Pipeline"),
    ("gui.positions", "Positions"),
    ("gui.exit_signals", "Exit signals"),
    ("gui.hedge", "Hedge"),
    ("gui.portfolio_risk", "Portfolio risk"),
    ("gui.strategies", "Strategies"),
    ("gui.backtest", "Backtest"),
]


@gui_bp.route("/language", methods=["POST"])
def set_language():
    locale = request.form.get("locale")
    if locale not in SUPPORTED_LOCALES:
        abort(400)
    target = request.form.get("next", "/")
    decoded = unquote(unquote(target))
    try:
        parts = urlsplit(decoded)
        safe = (
            not parts.scheme and not parts.netloc
            and decoded.startswith("/") and not decoded.startswith("//")
            and "\\" not in decoded
            and not any(ord(c) < 32 or ord(c) == 127 for c in decoded)
        )
    except ValueError:
        safe = False
    response = redirect(target if safe else url_for("gui.dashboard"), code=303)
    response.set_cookie(
        LOCALE_COOKIE, locale, max_age=365 * 24 * 60 * 60,
        httponly=True, samesite="Lax", secure=request.is_secure,
    )
    return response


def get_db():
    if "db" not in g:
        g.db = get_db_connection()
    return g.db


@gui_bp.teardown_app_request
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


@gui_bp.app_errorhandler(DatabaseUnavailable)
def handle_db_unavailable(error):
    message = str(error)
    if message == "DATABASE_URL is not set. See .env.example.":
        message = _(message)
    elif message.startswith("Could not connect to PostgreSQL: "):
        message = _("Could not connect to PostgreSQL: {details}", details=message.split(": ", 1)[1])
    return render_template("error.html", nav_items=NAV_ITEMS, message=message), 503


# ---------------------------------------------------------------- 11.1 Dashboard

@gui_bp.route("/")
def dashboard():
    conn = get_db()
    return render_template(
        "dashboard.html",
        nav_items=NAV_ITEMS,
        fund=queries.get_fund_metadata(conn),
        snapshot=queries.get_latest_portfolio_snapshot(conn),
        stages=queries.get_pipeline_stage_status(conn),
        picks=queries.get_todays_pick(conn),
        risk=queries.get_latest_portfolio_risk_snapshot(conn),
    )


# ---------------------------------------------------------------- 11.2 Returns

@gui_bp.route("/returns")
def returns():
    conn = get_db()
    return render_template(
        "returns.html", nav_items=NAV_ITEMS, rows=queries.get_trailing_returns(conn)
    )


# ---------------------------------------------------------------- 11.3 Universe & Ingestion

@gui_bp.route("/universe")
def universe():
    conn = get_db()
    sector = request.args.get("sector") or None
    return render_template(
        "universe.html",
        nav_items=NAV_ITEMS,
        progress=queries.get_ingestion_progress(conn),
        tickers=queries.get_universe(conn, sector=sector),
        sectors=queries.get_universe_sectors(conn),
        selected_sector=sector,
        changes=queries.get_recent_universe_changes(conn),
    )


@gui_bp.route("/universe/add", methods=["POST"])
def universe_add():
    conn = get_db()
    ticker = request.form.get("ticker", "")
    if not ticker.strip():
        flash(_("Enter a ticker symbol."), "error")
        return redirect(url_for("gui.universe"))
    queries.add_manual_ticker(
        conn, ticker, request.form.get("company_name"), request.form.get("sector")
    )
    flash(_("Added {ticker} to the universe.", ticker=ticker.strip().upper()), "success")
    return redirect(url_for("gui.universe"))


@gui_bp.route("/universe/bulk-upload", methods=["POST"])
def universe_bulk_upload():
    """Bulk ticker upload from a plain .txt file — one ticker per line
    and/or comma-separated, both accepted (parse_bare_ticker_list
    handles either). Deliberately does NOT do inline sector/company-name
    enrichment here (that would mean a synchronous yfinance call per
    ticker inside an HTTP request — slow, and risks Render's request
    timeout on a large list). Tickers land with is_active=TRUE,
    source='manual', sector/company_name left NULL — the same "cheap
    metadata write only, no fetch triggered inline" rule this file's
    module docstring already establishes for the single-ticker add
    route. Enriching sector afterward is a deliberate separate CLI step
    (scripts/lookup_ticker_sectors.py -> scripts/upload_manual_tickers.py),
    not squeezed into this request."""
    conn = get_db()
    uploaded_file = request.files.get("ticker_file")
    if not uploaded_file or not uploaded_file.filename:
        flash(_("Choose a .txt file of tickers to upload."), "error")
        return redirect(url_for("gui.universe"))

    try:
        text = uploaded_file.read().decode("utf-8")
    except UnicodeDecodeError:
        flash(_("Could not read that file as text — make sure it's a plain .txt file."), "error")
        return redirect(url_for("gui.universe"))

    tickers = parse_bare_ticker_list(text)
    if not tickers:
        flash(_("No tickers found in that file."), "error")
        return redirect(url_for("gui.universe"))

    result = upload_manual_tickers(conn, [{"ticker": t} for t in tickers], run_type="manual", triggered_by="gui")
    flash(
        _("Uploaded {count} ticker(s) from {filename}. Sector/company name left blank — run scripts/lookup_ticker_sectors.py to enrich them.",
          count=result["added"], filename=uploaded_file.filename),
        "success",
    )
    return redirect(url_for("gui.universe"))


@gui_bp.route("/universe/prioritize", methods=["POST"])
def universe_prioritize():
    conn = get_db()
    queries.prioritize_ticker(conn, request.form["ticker"], request.form["data_type"])
    flash(_("{ticker} moved to the front of the next {data_type} run.",
            ticker=request.form["ticker"].upper(), data_type=display_value(request.form["data_type"])), "success")
    return redirect(url_for("gui.universe"))


@gui_bp.route("/universe/force-refresh", methods=["POST"])
def universe_force_refresh():
    conn = get_db()
    queries.force_refresh_ticker(conn, request.form["ticker"], request.form["data_type"])
    flash(_("{ticker} reset to pending — will re-fetch next cron run.", ticker=request.form["ticker"].upper()), "success")
    return redirect(url_for("gui.universe"))


# ---------------------------------------------------------------- 11.4 Pipeline Runner

@gui_bp.route("/pipeline")
def pipeline():
    conn = get_db()
    return render_template(
        "pipeline.html",
        nav_items=NAV_ITEMS,
        stages=queries.get_pipeline_stage_status(conn),
        runs=queries.get_pipeline_runs(conn, limit=30),
        rankings=queries.get_latest_ml_rankings(conn),
        latest_scores=queries.get_latest_factor_scores(conn),
    )


@gui_bp.route("/pipeline/run-factor-scoring", methods=["POST"])
def pipeline_run_factor_scoring():
    conn = get_db()
    from src.scoring import run_factor_scoring as run_factor_scoring_module

    try:
        with JobRun(conn, stage="factor_scoring", run_type="manual", triggered_by="gui") as job:
            summary = run_factor_scoring_module.run(conn, job=job)
        flash(_("Factor scoring complete: {summary}", summary=format_scoring_summary(summary)), "success")
    except InputError as exc:
        flash(_(str(exc)), "error")
    except Exception:
        current_app.logger.exception("Factor scoring failed")
        flash(_("Factor scoring failed. Check the run history for details."), "error")
    return redirect(url_for("gui.pipeline"))


@gui_bp.route("/pipeline/run-ml-ranking", methods=["POST"])
def pipeline_run_ml_ranking():
    from src.scoring import ml_ranking

    conn = get_db()
    try:
        result = ml_ranking.run(conn, None, run_type="manual", triggered_by="gui")
    except ml_ranking.RankingUnavailable as exc:
        flash(_(str(exc)), "error")
    except Exception:
        current_app.logger.exception("ML ranking failed")
        flash(_("ML ranking failed. Check the run history for details."), "error")
    else:
        flash(_("Ranked {count} stocks for {day} using model {model}.",
                count=len(result.scores), day=result.score_date,
                model=result.model_version), "success")
    return redirect(url_for("gui.pipeline"), code=303)


# ---------------------------------------------------------------- 11.5 Positions & Trades

@gui_bp.route("/positions")
def positions():
    conn = get_db()
    sleeve = request.args.get("sleeve") or None
    side = request.args.get("side") or None
    return render_template(
        "positions.html",
        nav_items=NAV_ITEMS,
        upcoming_picks=queries.get_upcoming_picks(conn),
        positions=queries.get_positions(conn),
        trades=queries.get_trades(conn, sleeve=sleeve, side=side),
        signal_vs_execution=queries.get_signal_vs_execution(conn),
        selected_sleeve=sleeve,
        selected_side=side,
    )


# ---------------------------------------------------------------- 11.6 Exit Signals

@gui_bp.route("/exit-signals")
def exit_signals():
    conn = get_db()
    return render_template(
        "exit_signals.html",
        nav_items=NAV_ITEMS,
        signals=queries.get_exit_signals(conn),
        rules=queries.get_exit_rules_config(conn),
    )


# ---------------------------------------------------------------- 11.7 Hedge Sleeve

@gui_bp.route("/hedge")
def hedge():
    conn = get_db()
    return render_template(
        "hedge.html",
        nav_items=NAV_ITEMS,
        latest=queries.get_latest_hedge_state(conn),
        history=queries.get_hedge_history(conn),
    )


# ---------------------------------------------------------------- 11.8 Portfolio Risk

@gui_bp.route("/portfolio-risk")
def portfolio_risk():
    conn = get_db()
    return render_template(
        "portfolio_risk.html",
        nav_items=NAV_ITEMS,
        history=queries.get_portfolio_risk_history(conn),
        latest=queries.get_latest_portfolio_risk_snapshot(conn),
    )


# ---------------------------------------------------------------- Strategy library and historical execution

@gui_bp.route("/strategies", methods=["GET", "POST"])
def strategies():
    # Keep old edit links and form submissions working.
    if request.args.get("edit") or request.method == "POST":
        return strategy_form(request.args.get("edit") or None)
    return render_template("strategies.html", nav_items=NAV_ITEMS, strategies=queries.get_strategies(get_db()))


@gui_bp.route("/strategies/new", methods=["GET", "POST"])
@gui_bp.route("/strategies/<edit_id>/edit", methods=["GET", "POST"])
def strategy_form(edit_id=None):
    conn = get_db()
    editing = None
    if edit_id:
        editing = queries.get_strategy(conn, edit_id)
        if not editing:
            abort(404)
    if request.method == "POST":
        from src.backtest.service import create_strategy

        try:
            key = create_strategy(conn, request.form, edit_id=edit_id)
        except InputError as exc:
            flash(_(str(exc)), "error")
        else:
            flash(_("Strategy saved."), "success")
            return redirect(url_for("gui.strategies", _anchor=f"strategy-{key}"), code=303)
    return render_template("strategy_form.html", nav_items=NAV_ITEMS, editing=editing,
                           fields=request.form if request.method == "POST" else editing or {})


@gui_bp.route("/backtest")
def backtest():
    conn = get_db()
    history = queries.get_history_range(conn)
    default_start = history["last"] - timedelta(days=364) if history and history["last"] else None
    return render_template(
        "backtest.html", nav_items=NAV_ITEMS, history=history, default_start=default_start,
        strategies=queries.get_strategies(conn), runs=queries.get_backtest_runs(conn),
        experiment_log=queries.get_backtest_experiment_log(conn),
    )


@gui_bp.route("/backtest/queue", methods=["POST"])
@gui_bp.route("/backtest/run", methods=["POST"])
def backtest_run():
    from src.backtest.service import execute

    conn = get_db()
    try:
        settings = Settings.parse(request.form)
        run_id = execute(conn, settings)
    except InputError as exc:
        flash(_(str(exc)), "error")
    except Exception:
        current_app.logger.exception("Backtest failed")
        flash(_("Backtest failed. Check the server log for details."), "error")
    else:
        return redirect(url_for("gui.backtest_result", run_id=run_id), code=303)
    return backtest()


@gui_bp.route("/backtest/<run_id>")
def backtest_result(run_id):
    try:
        day = date.fromisoformat(request.args["signal"]) if request.args.get("signal") else None
    except ValueError:
        abort(400)
    result = queries.get_backtest_result(get_db(), run_id, day)
    if not result:
        abort(404)
    run, days, orders, signal_day, signals, signal_dates = result
    nav = [run["config_snapshot"]["capital"]] + [float(d["total_nav"]) for d in days]
    low, high = min(nav), max(nav)
    points = " ".join(f"{i*1000/(len(nav)-1):.2f},{150-140*(n-low)/(high-low or 1):.2f}"
                      for i, n in enumerate(nav))
    return render_template(
        "backtest_result.html", nav_items=NAV_ITEMS, run=run, days=days, signal_day=signal_day,
        signals=signals, signal_dates=signal_dates, orders=orders, points=points, low=low, high=high,
    )
