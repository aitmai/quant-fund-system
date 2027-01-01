"""Language selection and translation coverage for the Flask interface."""

import ast
from pathlib import Path
from string import Formatter
import unittest
from unittest.mock import patch

from jinja2 import Environment, nodes

from src.gui.i18n import LOCALE_COOKIE, ZH_CN
from src.gui.db import DatabaseUnavailable
from tests.test_gui import _make_client, _stop_patchers


ROOT = Path(__file__).resolve().parents[1]


class TestInterfaceLanguages(unittest.TestCase):
    def setUp(self):
        self.client, self.patchers = _make_client()

    def tearDown(self):
        _stop_patchers(self.patchers)

    def test_switch_persists_and_preserves_page_and_query(self):
        response = self.client.post(
            "/language", data={"locale": "zh-CN", "next": "/universe?sector=Technology"},
            follow_redirects=True,
        )
        body = response.get_data(as_text=True)
        self.assertEqual(response.request.path, "/universe")
        self.assertEqual(response.request.args["sector"], "Technology")
        self.assertIn('<html lang="zh-CN">', body)
        self.assertIn("股票池与数据采集", body)
        self.assertIn('value="Technology" selected', body)
        self.assertIn("信息技术", body)
        self.assertIn('aria-pressed="true">中文', body)
        self.assertIn('<html lang="zh-CN">', self.client.get("/").get_data(as_text=True))
        response = self.client.post("/language", data={"locale": "en", "next": "/pipeline"}, follow_redirects=True)
        self.assertIn('<html lang="en">', response.get_data(as_text=True))
        self.assertIn("Pipeline Runner", response.get_data(as_text=True))

    def test_browser_preference_and_cookie_precedence(self):
        response = self.client.get("/", headers={"Accept-Language": "zh-TW, en;q=0.7"})
        self.assertIn('<html lang="zh-CN">', response.get_data(as_text=True))
        self.client.set_cookie(LOCALE_COOKIE, "en")
        response = self.client.get("/", headers={"Accept-Language": "zh-CN"})
        self.assertIn('<html lang="en">', response.get_data(as_text=True))
        self.assertIn("Accept-Language", response.vary)
        self.assertIn("Cookie", response.vary)

    def test_all_pages_render_in_chinese_and_keep_status_classes(self):
        self.client.set_cookie(LOCALE_COOKIE, "zh-CN")
        for path in ("/", "/returns", "/universe", "/pipeline", "/positions",
                     "/exit-signals", "/hedge", "/portfolio-risk", "/backtest"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                body = response.get_data(as_text=True)
                self.assertIn('<html lang="zh-CN">', body)
                self.assertIn("总览", body)
                self.assertIn("股票池", body)
        body = self.client.get("/pipeline").get_data(as_text=True)
        self.assertIn("status-complete", body)
        self.assertIn("已完成", body)
        self.assertIn("阶段 2 · 因子评分", body)
        self.assertIn("因子评分", body)

    def test_translated_form_feedback(self):
        self.client.set_cookie(LOCALE_COOKIE, "zh-CN")
        response = self.client.post("/universe/add", data={"ticker": "  "}, follow_redirects=True)
        self.assertIn("请输入股票代码。", response.get_data(as_text=True))
        response = self.client.post("/backtest/queue", data={"start_date": "invalid"}, follow_redirects=True)
        self.assertIn("请输入有效的开始和结束日期。", response.get_data(as_text=True))

    def test_saved_strategy_name_stays_literal_and_only_description_switches(self):
        strategy = dict(id="st-test", name="Dashboard", description_zh="中文介绍 <规则>",
                        description_en="An English description", entry_time="close",
                        exit_time="open", holding_days=3, signal_rule="previous_ml",
                        allocation_pct=100, min_probability_pct=0, pick_rank=1)
        with patch("src.gui.queries.get_strategies", return_value=[strategy]), \
                patch("src.gui.queries.get_strategy", return_value=strategy):
            for lang in ("zh-CN", "en"):
                self.client.set_cookie(LOCALE_COOKIE, lang)
                for path in ["/strategies", "/backtest?strategy=st-test"]:
                    body = self.client.get(path).get_data(as_text=True)
                    self.assertIn("Dashboard", body)
                    self.assertIn("T+3", body)
                    self.assertEqual("中文介绍 &lt;规则&gt;" in body, lang == "zh-CN")
                    self.assertEqual("An English description" in body, lang == "en")
                edit = self.client.get("/strategies?edit=st-test").get_data(as_text=True)
                self.assertIn("中文介绍 &lt;规则&gt;", edit)
                self.assertIn("An English description", edit)
                self.assertIn('value="Dashboard"', edit)

    def test_incomplete_description_keeps_other_form_values(self):
        self.client.set_cookie(LOCALE_COOKIE, "zh-CN")
        body = self.client.post("/strategies", data=dict(
            name="Daily", description_zh="我的交易规则", description_en="  ",
            entry_time="close", holding_days="5", exit_time="open")).get_data(as_text=True)
        self.assertIn("请填写策略名称、中文策略介绍和英文策略介绍。", body)
        self.assertIn("我的交易规则", body)
        self.assertIn('value="5"', body)

    def test_scoring_summary_and_database_error_are_translated(self):
        self.client.set_cookie(LOCALE_COOKIE, "zh-CN")
        summary = {
            "total_active": 3, "scored_at_least_one": 3,
            "momentum": {"populated": 3, "missing": 0, "insufficient_history": 0},
        }
        with patch("src.gui.routes.JobRun"), patch("src.scoring.run_factor_scoring.run", return_value=summary):
            response = self.client.post("/pipeline/run-factor-scoring", follow_redirects=True)
        self.assertIn("动量：已评分 3，缺失 0", response.get_data(as_text=True))
        with patch("src.gui.routes.get_db_connection", side_effect=DatabaseUnavailable(
            "Could not connect to PostgreSQL: <test>"
        )):
            response = self.client.get("/")
        self.assertEqual(response.status_code, 503)
        self.assertIn("无法连接 PostgreSQL：&lt;test&gt;", response.get_data(as_text=True))

    def test_invalid_locale_and_external_redirects_are_rejected(self):
        self.assertEqual(self.client.post("/language", data={"locale": "fr"}).status_code, 400)
        for target in ("https://example.com", "//example.com", "/%2fexample.com",
                       "/\\\\example.com", "/%0d%0aLocation:evil"):
            with self.subTest(target=target):
                response = self.client.post("/language", data={"locale": "zh-CN", "next": target})
                self.assertEqual(response.status_code, 303)
                self.assertEqual(response.headers["Location"], "/")


class TestTranslationCatalog(unittest.TestCase):
    def test_template_messages_and_format_fields_are_complete(self):
        env = Environment()
        messages = set()
        for path in (ROOT / "src/gui/templates").glob("*.html"):
            tree = env.parse(path.read_text(encoding="utf-8"))
            for call in tree.find_all(nodes.Call):
                if isinstance(call.node, nodes.Name) and call.node.name == "_":
                    if call.args and isinstance(call.args[0], nodes.Const):
                        messages.add(call.args[0].value)
        routes = ast.parse((ROOT / "src/gui/routes.py").read_text(encoding="utf-8"))
        for call in ast.walk(routes):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "_":
                if call.args and isinstance(call.args[0], ast.Constant):
                    messages.add(call.args[0].value)
        self.assertFalse(messages - ZH_CN.keys(), f"Missing translations: {messages - ZH_CN.keys()}")
        formatter = Formatter()
        def fields(text):
            return {field for _, field, _, _ in formatter.parse(text) if field is not None}
        for source, translated in ZH_CN.items():
            with self.subTest(source=source):
                self.assertEqual(fields(source), fields(translated))


if __name__ == "__main__":
    unittest.main()
