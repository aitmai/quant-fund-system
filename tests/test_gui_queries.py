"""
Tests for src/gui/queries.py SQL correctness — as opposed to test_gui.py,
which mocks every queries function away entirely to test routing/templates.
These verify the actual SQL text/params sent to the database for logic
that's easy to get subtly wrong (like deduplication), since a wrong
result here wouldn't show up as a crash — it would just silently return
the wrong (but plausible-looking) row.
"""

import unittest
from unittest.mock import MagicMock

from src.gui import queries


class TestGetLatestFactorScores(unittest.TestCase):
    """Read one complete snapshot so reruns cannot mix old and new members."""

    def _fake_conn(self, rows=None):
        conn = MagicMock()
        cursor = MagicMock()
        cursor.fetchall.return_value = rows or []
        conn.cursor.return_value.__enter__.return_value = cursor
        return conn, cursor

    def test_query_picks_one_completed_run(self):
        conn, cursor = self._fake_conn()
        queries.get_latest_factor_scores(conn, limit=25)

        executed_sql = cursor.execute.call_args[0][0]
        executed_params = cursor.execute.call_args[0][1]

        self.assertIn("j.status = 'complete'", executed_sql)
        self.assertIn("j.start_time DESC", executed_sql)
        self.assertIn("JOIN latest USING (run_id, score_date)", executed_sql)
        self.assertEqual(executed_params, (25,))

    def test_default_limit_is_25(self):
        conn, cursor = self._fake_conn()
        queries.get_latest_factor_scores(conn)
        self.assertEqual(cursor.execute.call_args[0][1], (25,))


if __name__ == "__main__":
    unittest.main()
