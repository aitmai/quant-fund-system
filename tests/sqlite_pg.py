"""In-memory stand-in for a psycopg2 connection, for tests that need the
real SQL to run rather than asserting on query strings. Covers only the
Postgres syntax the price_history queries use."""

import re
import sqlite3
from datetime import date


class _Cursor:
    def __init__(self, raw):
        self._cur = raw.cursor()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._cur.close()

    @staticmethod
    def _param(value):
        return value.isoformat() if isinstance(value, date) else value

    def execute(self, sql, params=()):
        flat = []
        for value in params:
            if isinstance(value, list):  # "= ANY(%s)" -> "IN (?, ?, ...)"
                sql = re.sub(r"= ANY\(%s\)", f"IN ({', '.join(['?'] * len(value))})", sql, count=1)
                flat.extend(value)
            else:
                flat.append(self._param(value))
        self._cur.execute(sql.replace("%s", "?"), flat)

    def executemany(self, sql, rows):
        self._cur.executemany(sql.replace("%s", "?"), [[self._param(v) for v in row] for row in rows])

    def fetchall(self):
        def convert(value):
            is_date = isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", value)
            return date.fromisoformat(value) if is_date else value

        return [tuple(convert(v) for v in row) for row in self._cur.fetchall()]


class SqlitePriceDb:
    """`with conn:` commits or rolls back, matching psycopg2."""

    def __init__(self):
        self._raw = sqlite3.connect(":memory:")
        self._raw.execute(
            "CREATE TABLE price_history (ticker TEXT, date TEXT, open REAL, high REAL, low REAL, "
            "close REAL, volume INTEGER, adj_close REAL, PRIMARY KEY (ticker, date))"
        )

    def cursor(self):
        return _Cursor(self._raw)

    def __enter__(self):
        self._raw.__enter__()
        return self

    def __exit__(self, *exc):
        return self._raw.__exit__(*exc)

    def close(self):
        self._raw.close()

    def add_bars(self, ticker, dates, closes, adj_closes):
        with self:
            with self.cursor() as cur:
                cur.executemany(
                    "INSERT INTO price_history (ticker, date, close, adj_close) VALUES (%s, %s, %s, %s)",
                    [(ticker, d, c, a) for d, c, a in zip(dates, closes, adj_closes)],
                )

    def adj_closes(self, ticker):
        with self.cursor() as cur:
            cur.execute("SELECT adj_close FROM price_history WHERE ticker = %s ORDER BY date", (ticker,))
            return [row[0] for row in cur.fetchall()]
