"""
GUI smoke tests. Mocks every src.gui.queries function so these run without
a real Postgres connection — verifies routing, Jinja templates, and
url_for references all resolve, not the SQL itself (that's exercised by
manual testing against real Supabase, same as every other script here).
"""

import os
import unittest
from datetime import date, datetime
from decimal import Decimal
from unittest.mock import MagicMock, patch

os.environ.setdefault("DATABASE_URL", "postgresql://fake:fake@localhost/fake")

FIXTURES = {
    "get_fund_metadata": {"fund_start_date": date(2026, 6, 1), "initial_capital": 1_000_000, "total_cash_invested": 1_000_000},
    "get_latest_portfolio_snapshot": {"total_nav": 1_015_000, "long_sleeve_value": 900_000, "hedge_sleeve_value": 100_000, "cash_balance": 15_000, "daily_pnl": 1_500, "daily_return_pct": 0.15, "cumulative_return_pct": 1.5},
    "get_pipeline_stage_status": [
        {"stage": "universe_sync", "label": "Stage 1 · Universe Sync", "status": "complete",
         "row": {"start_time": datetime(2026, 7, 14, 13, 0), "triggered_by": "cron", "status": "complete", "error_message": None}},
        {"stage": "ingestion_price", "label": "Stage 1 · Price Ingestion", "status": "running",
         "row": {"start_time": datetime(2026, 7, 14, 14, 17), "triggered_by": "cron", "status": "running", "error_message": None}},
        {"stage": "factor_scoring", "label": "Stage 2 · Factor Scoring", "status": "failed",
         "row": {"start_time": datetime(2026, 7, 14, 9, 0), "triggered_by": "aitmai", "status": "failed", "error_message": "boom"}},
        {"stage": "ml_ranking", "label": "Stage 3 · ML Ranking", "status": "idle", "row": None},
    ],
    "get_todays_pick": [{"ticker": "AAPL", "dollar_allocated": 5000, "executed": False}],
    "get_upcoming_picks": [{"ticker": "WAT", "trade_date": date(2026, 7, 16), "dollar_allocated": 688.60, "target_vol": 0.15, "realized_vol": 0.218, "executed": False}],
    "get_latest_portfolio_risk_snapshot": {"portfolio_vol": 12.5, "portfolio_beta": 0.9, "sector_concentration": {"Technology": 22.0}, "factor_exposure": {"momentum": 0.4}},
    "get_trailing_returns": [
        {"label": "1 month", "has_history": True, "portfolio_return_pct": 1.2, "benchmark_return_pct": None},
        {"label": "5 years", "has_history": False, "portfolio_return_pct": None, "benchmark_return_pct": None},
    ],
    "get_ingestion_progress": [
        {"data_type": "price", "daily_budget": 400, "complete_count": 49, "total_count": 503, "remaining": 454, "days_remaining": 2},
    ],
    "get_universe": [{"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Technology", "market_cap": Decimal("3000000000000"), "source": "auto"}],
    "get_universe_sectors": ["Technology"],
    "get_recent_universe_changes": [{"change_date": date(2026, 7, 10), "ticker": "AAPL", "change_type": "added", "source_index": "sp500", "detected_by": "cron"}],
    "get_pipeline_runs": [{"run_id": "factor_scoring-abc123", "stage": "factor_scoring", "run_type": "manual", "status": "complete", "start_time": datetime(2026, 7, 14, 9, 0), "error_message": None}],
    "get_latest_factor_scores": [{"ticker": "AAPL", "score_date": date(2026, 7, 14), "momentum_z": 1.5, "quality_z": 0.8, "value_z": -0.3, "lowvol_z": 0.1}],
    "get_latest_ml_rankings": [],
    "get_positions": [],
    "get_trades": [],
    "get_signal_vs_execution": [],
    "get_exit_signals": [],
    "get_exit_rules_config": [{"rule_type": "min_hold", "threshold_value": 4, "lookback_period": "quarters"}],
    "get_latest_hedge_state": None,
    "get_hedge_history": [],
    "get_portfolio_risk_history": [],
    "get_backtest_runs": [],
    "get_strategies": [{"id": "a", "name": "Open test", "description_zh": "第一只股票", "description_en": "First stock",
                        "pick_rank": 1, "allocation_pct": 100, "min_probability_pct": 0, "trend_filter": False}],
    "get_history_range": {"first": date(2023, 1, 3), "last": date(2026, 12, 31), "tickers": 20},
    "get_backtest_experiment_log": [],
}


def _make_client():
    """Patches get_db_connection + every queries function, returns a test
    client and the list of active patchers.

    CONFIRMED (2026-07-14): the original version used raw `setattr(q, name,
    ...)` to stub queries functions, with no corresponding restore — only
    the get_db_connection patch was ever stopped in tearDown. That
    permanently replaced e.g. `queries.get_latest_factor_scores` with a
    static-value lambda for the REST OF THE PYTEST SESSION, silently
    breaking any test file that imports the real queries module and runs
    afterward (confirmed via test_gui_queries.py failing only when run
    after this file, never in isolation). Fixed by using patch.object for
    every stub, which correctly restores the original function on
    p.stop() — same as the get_db_connection patch already did it right.
    """
    patchers = [patch("src.gui.routes.get_db_connection", return_value=MagicMock())]

    import src.gui.queries as q
    for name, val in FIXTURES.items():
        patchers.append(patch.object(q, name, lambda conn, *a, __v=val, **kw: __v))

    for p in patchers:
        p.start()

    from src.gui import create_app
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client(), patchers


def _stop_patchers(patchers):
    for p in patchers:
        p.stop()


class TestGuiRoutesRender(unittest.TestCase):
    def setUp(self):
        self.client, self.patchers = _make_client()

    def tearDown(self):
        _stop_patchers(self.patchers)

    def test_all_get_routes_render_200(self):
        routes = [
            "/", "/returns", "/universe", "/universe?sector=Technology", "/pipeline",
            "/positions", "/positions?sleeve=long", "/exit-signals", "/hedge",
            "/portfolio-risk", "/backtest", "/strategies",
        ]
        for route in routes:
            with self.subTest(route=route):
                resp = self.client.get(route)
                self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True)[:500])

    def test_nav_bar_present_on_every_screen(self):
        """DESIGN.md §11: 'No screen should render a partial nav; all eight
        tabs are always present regardless of which page is active.'"""
        tabs = ["Dashboard", "Returns", "Universe", "Pipeline", "Positions", "Exit signals", "Hedge", "Backtest"]
        for route in ["/", "/universe", "/backtest"]:
            body = self.client.get(route).get_data(as_text=True)
            for tab in tabs:
                with self.subTest(route=route, tab=tab):
                    self.assertIn(tab, body)

    def test_universe_formats_postgres_numeric_market_cap(self):
        body = self.client.get("/universe").get_data(as_text=True)
        self.assertIn("$3000.0B", body)

    def test_latest_ranking_marks_imputed_inputs_and_preserves_ties(self):
        self.assertNotIn('id="ml-rankings"', self.client.get("/pipeline").get_data(as_text=True))
        rows = [
            dict(rank=1, score_date=date(2026, 12, 31), model_version="test-model",
                 ticker=ticker, p_outperform=Decimal("0.1234"), available=count)
            for ticker, count in [("ABC", 3), ("XYZ", 0)]
        ]
        with patch("src.gui.queries.get_latest_ml_rankings", return_value=rows):
            for lang, marker in [("en", "All inputs imputed"), ("zh-CN", "全部因子由中位数填补")]:
                with self.subTest(lang=lang):
                    body = self.client.get("/pipeline", headers={"Accept-Language": lang}).get_data(as_text=True)
                    self.assertIn('href="#ml-rankings"', body)
                    self.assertIn("test-model", body)
                    self.assertEqual(body.count("12.34%"), 2)
                    self.assertEqual(body.count('<td class="mono">1</td>'), 2)
                    self.assertIn("3 / 4", body)
                    self.assertIn(marker, body)

    def test_insufficient_history_shown_not_fabricated(self):
        body = self.client.get("/returns").get_data(as_text=True)
        self.assertIn("Insufficient history", body)

    def test_zero_daily_budget_does_not_render_literal_none(self):
        # CONFIRMED (2026-07-14): queries.get_ingestion_progress() returns
        # days_remaining=None when daily_budget is 0/unset (ceiling-division
        # guard). The template had no None-guard, so it would render the
        # literal text "None day(s) left" on screen for that data_type.
        import src.gui.queries as q
        zero_budget_progress = [
            {"data_type": "fundamentals", "daily_budget": 0, "complete_count": 0,
             "total_count": 503, "remaining": 503, "days_remaining": None},
        ]
        original = q.get_ingestion_progress
        q.get_ingestion_progress = lambda conn, *a, **kw: zero_budget_progress
        try:
            body = self.client.get("/universe").get_data(as_text=True)
            self.assertNotIn("None day(s)", body)
            self.assertIn("no daily budget configured", body)
        finally:
            q.get_ingestion_progress = original


class TestGuiWriteActions(unittest.TestCase):
    def setUp(self):
        self.client, self.patchers = _make_client()
        import src.gui.queries as q
        self.add_calls = []

        def _record_add(*a, **kw):
            self.add_calls.append((a, kw))

        import src.scoring.run_factor_scoring as rfs
        import src.job_run as jr

        extra_patches = [
            patch.object(q, "add_manual_ticker", _record_add),
            patch.object(q, "prioritize_ticker", lambda *a, **kw: None),
            patch.object(q, "force_refresh_ticker", lambda *a, **kw: None),
            patch.object(rfs, "run", lambda conn, job=None, score_date=None: {"total_active": 503}),
            patch.object(jr.JobRun, "__enter__", lambda self: self),
            patch.object(jr.JobRun, "__exit__", lambda self, *a: False),
        ]
        for p in extra_patches:
            p.start()
        self.patchers.extend(extra_patches)

    def tearDown(self):
        _stop_patchers(self.patchers)

    def test_add_manual_ticker(self):
        resp = self.client.post("/universe/add", data={"ticker": "TSLA", "sector": "Consumer"}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(self.add_calls), 1)

    def test_add_manual_ticker_blank_rejected_without_db_call(self):
        resp = self.client.post("/universe/add", data={"ticker": "  "}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(self.add_calls), 0)

    def test_run_factor_scoring_now(self):
        resp = self.client.post("/pipeline/run-factor-scoring", follow_redirects=True)
        self.assertEqual(resp.status_code, 200)

    def test_ml_ranking_post_redirects_and_records_gui_trigger(self):
        from src.scoring.ml_ranking import RankingResult
        url = "/pipeline/run-ml-ranking"
        self.assertEqual(self.client.get(url).status_code, 405)
        self.assertIn(f'action="{url}"', self.client.get("/pipeline").get_data(as_text=True))
        result = RankingResult("model1", date(2026, 12, 1), [("ABC", 0.12)], date(2026, 12, 31), date(2026, 11, 25))
        with patch("src.scoring.ml_ranking.run", return_value=result) as run:
            response = self.client.post(url)
            self.assertEqual(response.status_code, 303)
            self.assertEqual(response.location, "/pipeline")
            self.assertIn("model1", self.client.get(response.location).get_data(as_text=True))
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs, {"run_type": "manual", "triggered_by": "gui"})

    def test_ml_ranking_missing_prices_and_unexpected_error(self):
        from src.scoring.ml_ranking import RankingUnavailable
        url = "/pipeline/run-ml-ranking"
        missing = RankingUnavailable("Missing prices for the requested session. Refresh local data first.")
        with patch("src.scoring.ml_ranking.run", side_effect=missing):
            response = self.client.post(url, headers={"Accept-Language": "zh-CN"}, follow_redirects=True)
            self.assertIn("缺少目标交易日的行情", response.get_data(as_text=True))
        with patch("src.scoring.ml_ranking.run", side_effect=ValueError("internal details")), \
                self.assertLogs(self.client.application.logger, level="ERROR"):
            response = self.client.post(url, follow_redirects=True)
            self.assertIn(b"ML ranking failed", response.data)
            self.assertNotIn(b"internal details", response.data)

    def test_legacy_submission_cannot_create_a_strategy_free_run(self):
        resp = self.client.post(
            "/backtest/queue",
            data={"run_name": "test", "start_date": "2020-01-01", "end_date": "2022-12-31"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Select a strategy first.", resp.data)

    def test_backtest_run_uses_selected_strategy_and_redirects_to_results(self):
        with patch("src.backtest.service.execute", return_value="bt-123") as execute:
            resp = self.client.post("/backtest/run", data={
                "strategy_id": "a", "start_date": "2025-02-03", "end_date": "2026-01-23",
                "factors": "price", "capital": "5000", "fee_bps": "1.5"})
        self.assertEqual(resp.status_code, 303)
        self.assertEqual(resp.location, "/backtest/bt-123")
        settings = execute.call_args.args[1]
        self.assertEqual(settings.strategy_id, "a")
        self.assertTrue(settings.price_only)
        self.assertEqual(settings.fee_bps, Decimal("1.5"))

    def test_strategy_list_separate_from_create_form(self):
        body = self.client.get("/strategies").get_data(as_text=True)
        self.assertNotIn('id="strategy-form"', body)
        self.assertIn('href="/strategies/new"', body)
        self.assertIn('href="/strategies/a/edit"', body)
        self.assertIn('href="/backtest?strategy=a"', body)
        new = self.client.get("/strategies/new").get_data(as_text=True)
        self.assertIn('id="strategy-form"', new)
        self.assertIn('href="/strategies">Cancel', new)
        self.assertNotIn("Open test", new)
        with patch("src.backtest.service.create_strategy", return_value="st-new") as save:
            response = self.client.post("/strategies/new", data={
                "name": "A", "description_zh": "介绍", "description_en": "B"})
        self.assertIsNone(save.call_args.kwargs["edit_id"])
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.location, "/strategies#strategy-st-new")

    def test_edit_initial_strategy_reuses_id_and_preserves_history_link(self):
        original = dict(FIXTURES["get_strategies"][0], id="prior-top1", latest_run="bt-history")
        path = "/strategies/prior-top1/edit"
        with patch("src.gui.queries.get_strategies", return_value=[original]), \
                patch("src.gui.queries.get_strategy", return_value=original), \
                patch("src.backtest.service.create_strategy", return_value=original["id"]) as save:
            body = self.client.get("/strategies").get_data(as_text=True)
            self.assertIn(f'href="{path}"', body)
            self.assertIn('href="/backtest/bt-history"', body)
            form = self.client.get(path).get_data(as_text=True)
            self.assertIn('value="Open test"', form)
            self.assertIn(f'action="{path}"', form)
            response = self.client.post(path, data={"name": "New name", "holding_days": "2"})
            self.assertEqual(response.location, "/strategies#strategy-prior-top1")
            self.assertEqual(save.call_args.kwargs["edit_id"], "prior-top1")
            self.assertEqual(save.call_args.args[1]["holding_days"], "2")

    def test_unknown_edit_cannot_create(self):
        with patch("src.gui.queries.get_strategy", return_value=None), \
                patch("src.backtest.service.create_strategy") as save:
            self.assertEqual(self.client.post("/strategies/missing/edit").status_code, 404)
            save.assert_not_called()

    def test_queue_backtest_invalid_date_shows_error_not_500(self):
        resp = self.client.post(
            "/backtest/queue",
            data={"start_date": "not-a-date", "end_date": "2022-12-31"},
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"valid start and end dates", resp.data)


class TestGuiDatabaseUnavailable(unittest.TestCase):
    def test_missing_database_url_renders_graceful_503(self):
        env_backup = os.environ.pop("DATABASE_URL", None)
        try:
            from src.gui import create_app
            app = create_app()
            app.config["TESTING"] = True
            resp = app.test_client().get("/")
            self.assertEqual(resp.status_code, 503)
            self.assertIn(b"reach the database", resp.data)
        finally:
            if env_backup is not None:
                os.environ["DATABASE_URL"] = env_backup


if __name__ == "__main__":
    unittest.main()
