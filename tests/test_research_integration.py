"""Opt-in PostgreSQL tests. All objects are local to one temporary session."""
import io
import os
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

from scripts import (compute_labels as legacy_labels, compute_training_labels, run_ingestion_cron,
                     run_universe_sync, upload_manual_tickers, run_factor_scoring_cron,
                     run_ml_ranking_cron, train_ml_ranking_model, run_correlation_filter_cron,
                     run_risk_sizing_cron)
from src.backtest import InputError
from src.backtest.engine import Settings
from src.backtest.service import execute, create_strategy
from src.gui import create_app, queries
from src.ingestion import price_ingestion, fundamentals_ingestion
from src.providers.price_provider_base import FundamentalsRow, PriceBar
from src.scoring import monthly_features
from src.scoring import ml_ranking, run_factor_scoring
from src.scoring.point_in_time import sessions

DSN = os.environ.get("RESEARCH_TEST_DSN")
DAY = date(2024, 12, 31)
FORM = dict(strategy_id="prior-top1", start_date="2024-10-01", end_date=str(DAY))
MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"


# CLI scripts use tuple cursors. Reuse the isolated session while
# letting each script finish its own transactions.
class CliConnection:
    def __init__(self, db):
        self.db = db

    def cursor(self, **kwargs):
        kwargs.setdefault("cursor_factory", psycopg2.extensions.cursor)
        return self.db.cursor(**kwargs)

    def __enter__(self):
        return self.db.__enter__()

    def __exit__(self, *args):
        return self.db.__exit__(*args)

    def close(self):
        self.db.rollback()

    rollback = close


@unittest.skipUnless(DSN, "Set RESEARCH_TEST_DSN for the PostgreSQL integration tests")
class TemporaryDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = psycopg2.connect(DSN, cursor_factory=RealDictCursor)
        cls.addClassCleanup(cls.db.close)
        with cls.db, cls.db.cursor() as cur:
            cur.execute("CREATE TEMP TABLE isolated(ok boolean)")
            cur.execute("SET search_path TO pg_temp")
            cur.execute("SELECT current_schema() AS schema")
            if not cur.fetchone()["schema"].startswith("pg_temp_"):
                raise RuntimeError("Temporary schema unavailable")
            for migration in sorted(MIGRATIONS.glob("*.sql")):
                cur.execute(migration.read_text(encoding="utf8"))
            cur.execute((MIGRATIONS / "010_research_audit.sql").read_text(encoding="utf8"))

    def query(self, sql, params=()):
        with self.db, self.db.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else None

    def invoke_cli(self, module, *args):
        with patch.object(module, "get_connection", return_value=CliConnection(self.db)), \
                patch("sys.argv", ["test", *args]):
            return module.main()


class TestIngestionFlow(TemporaryDatabase):
    def setUp(self):
        self.query("""TRUNCATE price_history, fundamentals, universe_changes, ingestion_state,
                      ingestion_daily_usage, job_runs, universe""")

    @patch("src.gui.queries.closed_session", return_value=DAY)
    def test_progress_uses_active_symbols_and_requires_an_actual_close(self, _):
        def progress():
            return {r["data_type"]: (r["complete_count"], r["total_count"])
                    for r in queries.get_ingestion_progress(self.db)}

        self.assertEqual(progress()["price"], (0, 0))
        queries.add_manual_ticker(self.db, "AAA", "Example", "Tech")
        queries.add_manual_ticker(self.db, "AAA", "", " ")
        self.assertEqual(self.query("SELECT sector FROM universe")[0]["sector"], "Tech")
        self.assertEqual(progress()["price"], (0, 1))
        queries.prioritize_ticker(self.db, "AAA", "price")
        self.assertEqual(self.query("SELECT priority_rank FROM ingestion_state")[0]["priority_rank"], 0)
        self.query("UPDATE ingestion_state SET fetch_status='complete'")
        self.assertEqual(progress()["price"], (0, 1))
        self.query("INSERT INTO price_history(ticker, date, close) VALUES ('AAA', %s, 10)", (DAY,))
        self.assertEqual(progress()["price"], (1, 1))
        self.query("UPDATE universe SET is_active=false")
        self.assertEqual(progress()["price"], (0, 0))

    def test_manual_symbol_survives_sync_and_imports_only_closed_sessions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "symbols.csv"
            path.write_text("ticker,sector\nabc,Tech\n,Energy\n", encoding="utf8")
            self.assertEqual(self.invoke_cli(upload_manual_tickers, "--file", str(path)), 0)
            path.write_text("ticker,sector\nabc,\n", encoding="utf8")
            self.assertEqual(self.invoke_cli(upload_manual_tickers, "--file", str(path)), 0)
        index = [dict(ticker="DEF", sector="Tech", cik="0000012345")]
        with patch("src.universe.index_sources.fetch_sp500_constituents", return_value=index):
            self.assertEqual(self.invoke_cli(run_universe_sync, "--manual", "--apply-liquidity-filter"), 0)
        self.assertEqual([(r["ticker"], r["sector"]) for r in self.query(
            "SELECT * FROM universe WHERE is_active ORDER BY ticker")], [("ABC", "Tech"), ("DEF", "Tech")])

        def fetch(conn, ticker, start, end):
            return [PriceBar(ticker, day, 10, 12, 9, 11, 11, 1000)
                    for day in (DAY, date(2025, 1, 2))], "yfinance"

        with patch.object(price_ingestion, "closed_session", return_value=DAY), \
                patch.object(price_ingestion, "fetch_with_fallback", side_effect=fetch) as prices, \
                patch.object(price_ingestion, "REQUEST_DELAY_SECONDS", 0), \
                patch.object(fundamentals_ingestion, "SECEdgarProvider") as provider, \
                patch.object(fundamentals_ingestion, "REQUEST_DELAY_SECONDS", 0):
            provider.return_value.fetch_fundamentals.return_value = [
                FundamentalsRow("DEF", date(2024, 9, 30), date(2024, 11, 1), .2, 12, .01, .4, .1)]
            self.assertEqual(self.invoke_cli(run_ingestion_cron, "--manual"), 0)
            self.assertEqual(self.invoke_cli(run_ingestion_cron, "--only", "price"), 0)
            self.assertEqual(prices.call_count, 2)
            self.assertEqual(provider.return_value.fetch_fundamentals.call_count, 1)
            queries.force_refresh_ticker(self.db, "abc", "price")
            self.assertEqual(self.invoke_cli(run_ingestion_cron, "--only", "price"), 0)
            self.assertEqual(prices.call_count, 3)
            self.assertLess(prices.call_args.args[2], DAY)
        self.assertEqual([r["date"] for r in self.query("SELECT date FROM price_history")], [DAY, DAY])
        state = self.query("SELECT * FROM ingestion_state WHERE data_type='fundamentals' ORDER BY ticker")
        self.assertEqual([r["fetch_status"] for r in state], ["pending", "complete"])
        self.assertEqual(self.query("SELECT filed_date FROM fundamentals")[0]["filed_date"], date(2024, 11, 1))

    def test_yesterdays_quote_and_stale_status_do_not_hide_missing_session(self):
        prior = date(2024, 12, 30)
        self.query("INSERT INTO universe(ticker) VALUES ('AAA')")
        self.query("INSERT INTO price_history(ticker,date,close) VALUES ('AAA',%s,10)", (prior,))
        self.query("""INSERT INTO ingestion_state(ticker,data_type,fetch_status,last_fetched_date)
                      VALUES ('AAA','price','complete',%s)""", (DAY,))
        valid = PriceBar("AAA", DAY, 10, 11, 9, 11, 11, 1000)
        conn = CliConnection(self.db)
        with patch.object(price_ingestion, "closed_session", return_value=DAY), \
                patch.object(price_ingestion, "REQUEST_DELAY_SECONDS", 0), \
                patch.object(price_ingestion, "fetch_with_fallback", side_effect=[
                    ([], "yfinance"), ([valid], "yfinance")]) as fetch:
            self.assertEqual(price_ingestion.run(conn)["failed"], 1)
            self.assertEqual(self.query("SELECT fetch_status FROM ingestion_state")[0]["fetch_status"], "pending")
            self.assertEqual(price_ingestion.run(conn)["succeeded"], 1)
            self.assertEqual(price_ingestion.run(conn)["processed"], 0)
            self.assertEqual(fetch.call_count, 2)
            self.assertTrue(all(call.args[2:] == (DAY, DAY) for call in fetch.call_args_list))
        self.assertEqual(self.query("SELECT max(date) AS day FROM price_history")[0]["day"], DAY)
        self.assertEqual(price_ingestion.get_candidates(conn, 1, date(2025, 1, 2)), [("AAA", DAY, 0)])


class TestResearchDatabase(TemporaryDatabase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with cls.db, cls.db.cursor() as cur:
            rng = np.random.default_rng(712)
            days = sessions(date(2019, 1, 2), DAY).date
            for ticker in ["AAA", "BBB", "CCC", "DDD", "SOLO"]:
                cur.execute("INSERT INTO universe(ticker,sector) VALUES (%s,%s)",
                            (ticker, "Energy" if ticker == "SOLO" else "Tech"))
                px = np.round(100 * np.exp(np.cumsum(rng.normal(0, .01, len(days)))), 3)
                execute_values(cur, """
                    INSERT INTO price_history(ticker,date,open,close,adj_close,volume) VALUES %s
                """, [(ticker, d, float(p), float(p + 1), float(p + 1), 30000)
                      for d, p in zip(days, px)], page_size=1000)
                cur.execute("""
                    INSERT INTO fundamentals(ticker,report_date,filed_date,roe)
                    VALUES (%s,'2022-03-31','2022-03-31',100), (%s,'2022-06-30','2022-08-01',%s)
                """, (ticker, ticker, float(rng.normal())))

    def setUp(self):
        with self.db, self.db.cursor() as cur:
            cur.execute("TRUNCATE ingestion_state, universe_changes, training_labels")
            cur.execute("DELETE FROM universe WHERE ticker NOT IN ('AAA','BBB','CCC','DDD','SOLO')")
            cur.execute("""TRUNCATE backtest_runs, backtest_daily_signals, backtest_portfolio_snapshots,
                           backtest_trades, backtest_metrics, backtest_segments, backtest_daily_picks,
                           backtest_model_versions, backtest_experiment_log, factor_scores, ml_rankings, job_runs""")
        app = create_app()
        app.testing = True
        self.client = app.test_client()
        self.enterContext(patch("src.gui.routes.get_db", return_value=self.db))
        self.addCleanup(self.db.rollback)

    def page(self, url, lang="en"):
        res = self.client.get(url, headers={"Accept-Language": lang})
        self.db.rollback()
        self.assertEqual(res.status_code, 200)
        return res.get_data(as_text=True)

    def test_daily_equals_range_for_identical_session_and_no_fallback(self):
        key = execute(self.db, Settings.parse(FORM))
        for day in [date(2024, 10, 1), date(2024, 11, 25), DAY]:
            result = ml_ranking.run(self.db, day, run_type="cron", triggered_by="test")
            self.assertEqual(len(result.scores), 4)
            self.assertLess(result.label_end, day.replace(day=1))
            self.assertNotIn("SOLO", dict(result.scores))
            rows = self.query("""
                SELECT r.*, s.model_ref, s.probability, s.pick_rank AS expected, s.label_end AS cutoff,
                       f.momentum_z AS momentum, s.momentum_z AS expected_momentum
                FROM ml_rankings r JOIN backtest_daily_signals s ON s.ticker=r.ticker AND s.session_date=r.score_date
                JOIN factor_scores f ON f.run_id=r.run_id AND f.ticker=r.ticker
                WHERE r.score_date=%s AND s.backtest_id=%s
            """, (day, key))
            self.assertEqual(len(rows), 4)
            for r in rows:
                self.assertEqual(float(r["p_outperform"]), r["probability"])
                self.assertEqual(r["expected"], r["pick_rank"])
                self.assertEqual(r["model_ref"], r["model_version"])
                self.assertEqual(r["label_end"], r["cutoff"])
                self.assertAlmostEqual(float(r["momentum"]), r["expected_momentum"], places=11)
        run_factor_scoring.run(self.db, score_date=DAY)
        self.assertEqual(self.query("""
            SELECT count(*) AS n FROM (
              SELECT ticker FROM factor_scores WHERE score_date=%s GROUP BY ticker
              HAVING count(*)<>2 OR count(DISTINCT (momentum_z, quality_z, value_z, lowvol_z))<>1
            ) d
        """, (DAY,))[0]["n"], 0)
        with self.assertRaises(ml_ranking.RankingUnavailable):
            ml_ranking.run(self.db, date(2019, 1, 3), run_type="manual", triggered_by="test")
        self.assertEqual(self.query("SELECT count(*) AS n FROM ml_rankings")[0]["n"], 12)

    def test_gui_bilingual_edit_run_fills_and_snapshot(self):
        strategy = dict(name="Overnight", description_zh="隔夜", description_en="Original text",
                        entry_time="close", holding_days="1", exit_time="open", signal_rule="confirmed_ml")
        response = self.client.post("/strategies/new", data=strategy)
        self.assertEqual(response.status_code, 303)
        key = response.location.split("#strategy-")[-1]
        self.assertIn("Original text", self.page("/strategies"))
        self.assertIn("隔夜", self.page("/strategies/" + key + "/edit", "zh-CN"))
        self.assertIn(key, self.page("/backtest?strategy=" + key))
        resp = self.client.post("/backtest/run", data=dict(FORM, strategy_id=key, minimum_fee="2.50",
                                volume_pct=".1", sell_fee_bps="2", fee_bps="1", slippage_bps="3"))
        self.assertEqual(resp.status_code, 303)
        self.assertIn("Original text", self.page(resp.location))
        self.assertIn("滑点成本", self.page(resp.location + "?signal=2024-10-08", "zh-CN"))
        strategy["description_en"] = "Updated text"
        self.assertEqual(self.client.post("/strategies/" + key + "/edit", data=strategy).status_code, 303)
        self.assertIn("Original text", self.page(resp.location))
        self.assertIn("Updated text", self.page("/strategies"))
        totals = self.query("""
            SELECT count(*) AS n, sum(transaction_cost) AS fees, sum(slippage_cost) AS slip,
                   bool_and(signal_date<entry_date AND entry_date<=sim_date AND quantity<=30
                        AND quantity<=requested_qty AND transaction_cost>=2.5
                        AND slippage_cost=abs(price-reference_price)*quantity) AS valid
            FROM backtest_trades
        """)[0]
        self.assertGreater(totals["n"], 2)
        self.assertTrue(totals["valid"])
        saved = self.query("SELECT summary FROM backtest_runs")[0]["summary"]
        self.assertAlmostEqual(saved["total_cost"], float(totals["fees"] + totals["slip"]))
        self.assertGreater(saved["reduced_orders"], 0)
        with self.assertRaises(InputError):
            create_strategy(self.db, strategy)
        with self.assertRaises(InputError):
            create_strategy(self.db, strategy, edit_id="missing")

    def test_rank_publish_and_backtest_rollback(self):
        with patch("src.scoring.ml_ranking.closed_session", return_value=DAY):
            for _ in range(2):
                self.assertEqual(self.client.post("/pipeline/run-ml-ranking").status_code, 303)
        self.assertIn("SOLO", self.page("/pipeline"))
        self.assertEqual(len(queries.get_latest_ml_rankings(self.db)), 4)
        self.db.rollback()
        self.query("ALTER TABLE ml_rankings ADD CONSTRAINT inject_failure CHECK (false) NOT VALID")
        try:
            with self.assertRaises(psycopg2.errors.CheckViolation):
                ml_ranking.run(self.db, DAY, run_type="manual", triggered_by="test")
        finally:
            self.query("ALTER TABLE ml_rankings DROP CONSTRAINT inject_failure")
        self.assertEqual(self.query("SELECT count(*) AS n FROM factor_scores")[0]["n"], 10)
        self.assertEqual(self.query("SELECT count(*) AS n FROM job_runs WHERE status='failed'")[0]["n"], 1)
        with patch("src.backtest.service._save_ledger", side_effect=RuntimeError("interrupted")), \
                self.assertRaises(RuntimeError):
            execute(self.db, Settings.parse(FORM))
        self.assertEqual(self.query("SELECT count(*) AS n FROM backtest_runs")[0]["n"], 0)
        self.assertEqual(self.query("SELECT count(*) AS n FROM backtest_daily_signals")[0]["n"], 0)

    def test_no_history_no_strategy_and_unreachable_rank(self):
        for data in [dict(FORM, strategy_id="missing"),
                     dict(FORM, start_date="2019-01-10", end_date="2019-02-15")]:
            with self.assertRaises(InputError):
                execute(self.db, Settings.parse(data))
        key = create_strategy(self.db, dict(name="No orders", description_zh="空仓",
                                           description_en="Never", pick_rank=100))
        rid = execute(self.db, Settings.parse(dict(FORM, factors="price", strategy_id=key)))
        self.assertIn("No prior rank", self.page("/backtest/" + rid))
        self.assertIsNone(queries.get_backtest_result(self.db, "missing"))
        self.db.rollback()
        with self.assertRaises(psycopg2.errors.CheckViolation):
            self.query("UPDATE backtest_daily_signals SET label_end=session_date WHERE pick_rank=1")
        with self.assertRaises(psycopg2.errors.CheckViolation):
            self.query("UPDATE backtest_portfolio_snapshots SET signal_date=sim_date")

    def test_cli_from_factor_scores_through_holiday_aware_position_sizing(self):
        def invoke(module, day=DAY):
            option = "--as-of-date" if module == train_ml_ranking_model else "--score-date"
            return self.invoke_cli(module, option, str(day))

        self.assertEqual(invoke(run_factor_scoring_cron), 0)
        self.assertEqual(invoke(train_ml_ranking_model), 0)
        self.assertEqual(invoke(run_ml_ranking_cron), 0)
        invoke(run_correlation_filter_cron)
        invoke(run_risk_sizing_cron)
        self.assertEqual(self.query("SELECT DISTINCT trade_date FROM daily_picks")[0]["trade_date"],
                         date(2025, 1, 2))
        model = self.query("SELECT * FROM ml_models")[0]
        scores = self.query("SELECT * FROM ml_rankings")
        self.assertEqual(model["coefficients"], scores[0]["feature_importance"])
        self.assertTrue(model["model_version"].startswith(scores[0]["model_version"]))
        self.assertEqual(invoke(train_ml_ranking_model, date(2019, 1, 3)), 1)
        self.assertEqual(invoke(run_factor_scoring_cron, date(2024, 12, 25)), 1)

    def test_legacy_label_exports_skip_immature_outcomes_and_deduplicate_runs(self):
        conn = CliConnection(self.db)
        earlier = date(2024, 10, 1)
        self.assertTrue(monthly_features.fetch_monthly_labels(conn, DAY).empty)
        self.assertEqual(legacy_labels.compute_labels(conn)["candidates"], 0)
        for day in (earlier, DAY):
            self.assertEqual(self.invoke_cli(run_factor_scoring_cron, "--score-date", str(day)), 0)
        self.assertEqual(self.invoke_cli(run_ml_ranking_cron, "--score-date", str(earlier)), 0)
        result = legacy_labels.compute_labels(conn, horizon=21)
        self.assertEqual(result, {"candidates": 10, "labeled": 5, "not_yet_computable": 5})
        legacy = self.query("SELECT ticker, score_date, forward_return_pct FROM training_labels ORDER BY ticker")
        self.query("TRUNCATE training_labels")
        self.assertEqual(self.invoke_cli(compute_training_labels, "--horizon", "21"), 0)
        self.assertEqual(self.query("SELECT ticker, score_date, forward_return_pct FROM training_labels ORDER BY ticker"),
                         legacy)
        data = monthly_features.build_monthly_dataset(conn, DAY, months_back=3)
        self.assertEqual(set(data.month), {earlier})
        self.assertEqual(len(data), 5)
        self.assertEqual(legacy_labels.compute_labels(conn, horizon=21)["labeled"], 0)

    def test_data_maintenance_and_legacy_result_guards(self):
        for route, data in [
            ("/universe/add", dict(ticker="ZZZ", sector="Other")),
            ("/universe/prioritize", dict(ticker="ZZZ", data_type="price")),
            ("/universe/force-refresh", dict(ticker="ZZZ", data_type="price")),
            ("/universe/bulk-upload", {}),
            ("/universe/bulk-upload", {"ticker_file": (io.BytesIO(b"\\xff"), "invalid.txt")}),
            ("/universe/bulk-upload", {"ticker_file": (io.BytesIO(b" "), "empty.txt")}),
            ("/universe/bulk-upload", {"ticker_file": (io.BytesIO(b"ABC"), "list.txt")}),
        ]:
            self.assertIn(self.client.post(route, data=data).status_code, [302, 303])
            self.db.rollback()
        self.page("/positions?sleeve=long")
        self.page("/universe?sector=Other")
        self.page("/pipeline?stage=ml_ranking&run_type=manual")
        for url, code in [("/backtest/unknown", 404), ("/backtest/unknown?signal=bad", 400)]:
            self.assertEqual(self.client.get(url).status_code, code)
            self.db.rollback()
        with patch("src.scoring.run_factor_scoring.closed_session", side_effect=InputError("bad")):
            self.assertEqual(self.client.post("/pipeline/run-factor-scoring").status_code, 302)
        with patch("src.scoring.run_factor_scoring.run", side_effect=RuntimeError("failed")), \
                self.assertLogs(self.client.application.logger, level="ERROR"):
            self.assertEqual(self.client.post("/pipeline/run-factor-scoring").status_code, 302)
        with patch("src.backtest.service.execute", side_effect=RuntimeError("failed")), \
                self.assertLogs(self.client.application.logger, level="ERROR"):
            self.assertIn("Backtest failed", self.client.post("/backtest/run", data=FORM).get_data(as_text=True))

    def test_filing_refresh_cannot_replace_an_original_with_later_figures(self):
        from src.ingestion import fundamentals_ingestion as ingest
        from src.providers.price_provider_base import FundamentalsRow

        period = date(2022, 6, 30)
        original = FundamentalsRow("AAA", period, date(2022, 8, 1), .2, 12, .01, .5, .4)
        later = FundamentalsRow("AAA", period, date(2022, 9, 1), .9, 99, .9, .7, .3)
        placeholder = FundamentalsRow("AAA", period, period, 1, None, None, 1, None)
        existing = self.query("SELECT * FROM fundamentals WHERE ticker='AAA' AND report_date=%s", (period,))[0]
        self.addCleanup(self.query, """UPDATE fundamentals SET roe=%s,ev_ebitda=NULL,fcf_yield=NULL,
                        debt_equity=NULL,earnings_variance=NULL WHERE ticker='AAA' AND report_date=%s""",
                        (existing["roe"], period))
        ingest.upsert_fundamentals_rows(self.db, [])
        ingest.upsert_fundamentals_rows(self.db, [original, later, placeholder])
        original.ev_ebitda = None
        ingest.upsert_fundamentals_rows(self.db, [original])
        row = self.query("SELECT * FROM fundamentals WHERE ticker='AAA' AND report_date=%s", (period,))[0]
        self.assertEqual(float(row["roe"]), .2)
        self.assertEqual(row["ev_ebitda"], 12)
        self.assertEqual(row["filed_date"], date(2022, 8, 1))
        ingest.seed_new_tickers(self.db)
        ingest.mark_failure(self.db, "AAA", 0)
        ingest.mark_success(self.db, "AAA", DAY)
        self.assertEqual(self.query("SELECT fetch_status FROM ingestion_state WHERE ticker='AAA'")[0]["fetch_status"],
                         "complete")

    def test_database_pages_render_with_real_queries(self):
        for path in ["/", "/pipeline", "/positions", "/returns", "/hedge", "/portfolio-risk",
                     "/exit-signals", "/universe", "/strategies", "/backtest"]:
            with self.subTest(path=path):
                self.page(path)
