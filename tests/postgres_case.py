"""Base class for tests that need a real Postgres.

Set TEST_DATABASE_URL to run them (CI does); they are skipped without it.
DATABASE_URL is never read, and everything happens in a temporary schema
that is dropped afterwards.
"""

import os
import unittest
import uuid
from pathlib import Path

import psycopg2

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
MIGRATIONS = Path(__file__).parent.parent / "migrations"


@unittest.skipUnless(TEST_DATABASE_URL, "TEST_DATABASE_URL not set")
class PostgresTestCase(unittest.TestCase):
    cursor_factory = None

    def setUp(self):
        schema = f"test_{uuid.uuid4().hex[:12]}"
        self.conn = psycopg2.connect(
            TEST_DATABASE_URL, options=f"-c search_path={schema}", cursor_factory=self.cursor_factory
        )
        self.addCleanup(self.conn.close)
        self.addCleanup(self.query, f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        self.query(f"CREATE SCHEMA {schema}")
        for migration in sorted(MIGRATIONS.glob("*.sql")):
            self.query(migration.read_text(encoding="utf-8"))

    def query(self, sql, params=None):
        with self.conn:
            with self.conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall() if cur.description else None
