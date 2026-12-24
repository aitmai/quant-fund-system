"""Request boundary checks using Flask's test client and fictional data."""

import os
import secrets
import unittest
from io import BytesIO
from unittest.mock import patch

from bs4 import BeautifulSoup
from werkzeug.security import generate_password_hash

from src.gui import create_app


class DashboardProtection(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.app = create_app()
        self.client = self.app.test_client()

    def test_local_only_and_private_responses(self):
        self.assertNotEqual(self.app.secret_key, create_app().secret_key)
        self.assertEqual(self.client.get("/", base_url="http://example.test").status_code, 403)
        self.assertEqual(
            self.client.get("/", environ_base={"REMOTE_ADDR": "192.0.2.1"}).status_code, 403
        )
        response = self.client.get("/")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])

    def test_shared_requires_configuration_https_and_login(self):
        os.environ["QUANT_SHARED"] = "1"
        with self.assertRaises(RuntimeError):
            create_app()
        password = secrets.token_urlsafe()
        os.environ.update(
            QUANT_SECRET_KEY=secrets.token_urlsafe(32),
            QUANT_OPERATOR_HASH=generate_password_hash(password),
        )
        client = create_app().test_client()
        self.assertEqual(client.get("/").status_code, 403)
        url = "https://dashboard.example"
        self.assertEqual(client.get("/", base_url=url).status_code, 401)
        # Reaching the unconfigured DB after sign-in is expected in this fixture.
        self.assertEqual(
            client.get("/", base_url=url, auth=("operator", password)).status_code, 503
        )

    def test_request_guards_precede_database_access(self):
        with patch("src.gui.routes.get_db_connection") as connect:
            for path in (
                "/universe/add",
                "/universe/bulk-upload",
                "/universe/prioritize",
                "/universe/force-refresh",
                "/pipeline/run-factor-scoring",
                "/backtest/queue",
            ):
                with self.subTest(path=path):
                    self.assertEqual(self.client.post(path).status_code, 400)
            too_large = BytesIO(b"x" * (1024 * 1024 + 1))
            response = self.client.post(
                "/universe/bulk-upload", data={"ticker_file": (too_large, "test.txt")}
            )
            self.assertEqual(response.status_code, 413)
            connect.assert_not_called()

    @patch("src.gui.routes.get_db_connection")
    def test_form_ownership_and_upload_validation(self, connect):
        page = self.client.get("/universe")
        token = BeautifulSoup(page.data, "html.parser").find("input", attrs={"name": "csrf_token"})[
            "value"
        ]
        other = self.app.test_client()
        response = other.post("/universe/add", data={"ticker": "ABC", "csrf_token": token})
        self.assertEqual(response.status_code, 400)
        with patch("src.gui.routes.upload_manual_tickers") as upload:
            for payload, name in [
                (b"ABC", "test.bin"),
                (b"\xff", "bad.txt"),
                (b"ABC,invalid symbol!", "bad.txt"),
            ]:
                response = self.client.post(
                    "/universe/bulk-upload",
                    data={"csrf_token": token, "ticker_file": (BytesIO(payload), name)},
                    follow_redirects=True,
                )
                self.assertIn(b"flash-error", response.data)
            upload.assert_not_called()

    def test_database_error_is_not_returned_to_browser(self):
        os.environ["DATABASE_URL"] = "test"
        with patch("src.gui.db.psycopg2.connect", side_effect=Exception("private-test-value")):
            response = self.client.get("/")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn(b"private-test-value", response.data)

    @patch("src.gui.routes.get_db_connection")
    def test_every_page_and_form_requires_shared_login(self, connect):
        os.environ.update(
            QUANT_SHARED="1",
            QUANT_SECRET_KEY=secrets.token_urlsafe(32),
            QUANT_OPERATOR_HASH=generate_password_hash(secrets.token_urlsafe()),
        )
        app = create_app()
        client = app.test_client()
        for rule in app.url_map.iter_rules():
            if rule.endpoint.endswith(".static") or rule.endpoint == "static":
                continue
            for method in rule.methods - {"OPTIONS", "HEAD"}:
                with self.subTest(path=rule.rule, method=method):
                    response = client.open(
                        rule.rule, method=method, base_url="https://dashboard.example"
                    )
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
        connect.assert_not_called()

    @patch("src.gui.routes.get_db_connection")
    def test_read_only_demo_rejects_even_valid_form_sessions(self, connect):
        self.app.config["DEMO"] = True
        token = secrets.token_urlsafe()
        with self.client.session_transaction() as session:
            session["csrf"] = token
        for rule in self.app.url_map.iter_rules():
            if "POST" in rule.methods:
                with self.subTest(path=rule.rule):
                    response = self.client.post(rule.rule, data={"csrf_token": token})
                    self.assertEqual(response.status_code, 405)
        connect.assert_not_called()
