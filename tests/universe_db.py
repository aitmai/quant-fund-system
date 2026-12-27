"""In-memory database for the universe tests.

Runs the real SQL against tables built from the real migrations, so
constraints, ON CONFLICT and rollback are exercised without a Postgres server.
SQLite is not Postgres: it is looser about types, and the Postgres-only date
syntax these queries use (NOW and INTERVAL) is translated below.
"""

import re
import sqlite3
from datetime import date
from pathlib import Path

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"
TABLES = ("universe", "universe_changes", "price_history", "ingestion_state", "job_runs")


def _schema():
    initial = (MIGRATIONS / "001_initial_schema.sql").read_text(encoding="utf-8")
    for table in TABLES:
        ddl = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \(.*?\n\);", initial, re.S).group()
        yield ddl.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY")
    edgar = (MIGRATIONS / "003_sec_edgar_fundamentals.sql").read_text(encoding="utf-8")
    add_cik = re.search(r"ALTER TABLE universe ADD COLUMN IF NOT EXISTS cik \w+;", edgar).group()
    yield add_cik.replace("IF NOT EXISTS ", "")


def _to_sqlite(sql):
    def days_ago(match):
        function = "date" if match[1] == "CURRENT_DATE" else "datetime"
        return f"{function}('now', '-' || {match[2]} || ' days')"

    sql = re.sub(r"(CURRENT_DATE|NOW\(\)) - INTERVAL '(\S+) days?'", days_ago, sql)
    return sql.replace("NOW()", "datetime('now')").replace("%s", "?")


class _Cursor:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._cursor.close()

    def execute(self, sql, params=()):
        values = [p.isoformat() if isinstance(p, date) else p for p in params]
        self._cursor.execute(_to_sqlite(sql), values)

    def fetchall(self):
        return self._cursor.fetchall()


class UniverseDb:
    """Stands in for a psycopg2 connection: `with db:` commits on success and
    rolls back on an exception."""

    def __init__(self, tickers=()):
        self._db = sqlite3.connect(":memory:")
        self.close_count = 0
        for statement in _schema():
            self._db.execute(statement)
        self.add(tickers)

    def __enter__(self):
        self._db.__enter__()
        return self

    def __exit__(self, *exc):
        return self._db.__exit__(*exc)

    def cursor(self):
        return _Cursor(self._db.cursor())

    def rollback(self):
        self._db.rollback()

    def close(self):
        self.close_count += 1  # keep the data readable so tests can inspect it

    def add(self, tickers, source="auto", is_active=True):
        with self._db:
            self._db.executemany(
                "INSERT INTO universe (ticker, company_name, sector, source, is_active) VALUES (?, ?, 'Tech', ?, ?)",
                [(t, f"{t} Inc", source, is_active) for t in tickers],
            )

    def add_prices(self, ticker, close, volume, days, last=1):
        """One price a day for `days` days, the latest `last` days ago."""
        with self._db:
            self._db.executemany(
                "INSERT INTO price_history (ticker, date, close, volume) VALUES (?, date('now', ?), ?, ?)",
                [(ticker, f"-{ago} days", close, volume) for ago in range(last, last + days)],
            )

    def fail_when_logging(self, change_type):
        """Makes the database reject history rows of this type."""
        self._db.execute(
            f"CREATE TRIGGER fail BEFORE INSERT ON universe_changes WHEN NEW.change_type = '{change_type}' "
            "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        )

    def query(self, sql, params=()):
        return self._db.execute(sql, params).fetchall()

    def active(self):
        return {row[0] for row in self.query("SELECT ticker FROM universe WHERE is_active")}

    def history(self):
        return self.query("SELECT ticker, change_type FROM universe_changes ORDER BY id")

    def snapshot(self):
        """Every stock and every history row."""
        return self.query("SELECT * FROM universe") + self.query("SELECT * FROM universe_changes")

    def changes_since(self, before):
        """Rows that differ from an earlier snapshot(), at most five.
        Comparing two 503-row snapshots with assertEqual takes minutes to
        print its diff when it fails."""
        return sorted(set(self.snapshot()) ^ set(before), key=repr)[:5]
