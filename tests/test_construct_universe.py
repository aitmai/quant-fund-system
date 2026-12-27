import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import requests

from src.universe import construct_universe
from tests.universe_db import UniverseDb


def _fake_conn():
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    return conn, cursor


class TestUniverseCikPersistence(unittest.TestCase):
    @patch("src.universe.construct_universe.index_sources")
    def test_new_ticker_insert_includes_cik(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = [
            {"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Tech", "cik": "0000320193"}
        ]
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = []  # no existing auto tickers

        construct_universe.sync_index_universe(conn, include_sp500=True, include_russell1000=False)

        insert_calls = [c for c in cursor.execute.call_args_list if "INSERT INTO universe (" in c[0][0]]
        self.assertEqual(len(insert_calls), 1)
        # params tuple: (ticker, company_name, sector, today, cik)
        params = insert_calls[0][0][1]
        self.assertIn("0000320193", params)

    @patch("src.universe.construct_universe.index_sources")
    def test_backfills_cik_for_already_existing_ticker(self, mock_index_sources):
        # AAPL already exists (was synced before CIK column existed) —
        # sync should backfill cik via UPDATE, not just on INSERT.
        mock_index_sources.fetch_sp500_constituents.return_value = [
            {"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Tech", "cik": "0000320193"}
        ]
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [("AAPL",)]  # already an active auto ticker

        construct_universe.sync_index_universe(conn, include_sp500=True, include_russell1000=False)

        backfill_calls = [
            c for c in cursor.execute.call_args_list
            if "UPDATE universe SET cik" in c[0][0]
        ]
        self.assertEqual(len(backfill_calls), 1)
        self.assertEqual(backfill_calls[0][0][1], ("0000320193", "AAPL"))

    @patch("src.universe.construct_universe.index_sources")
    def test_no_backfill_attempted_when_source_has_no_cik(self, mock_index_sources):
        # Russell-1000-only (iShares) rows have no cik key at all.
        mock_index_sources.fetch_sp500_constituents.return_value = []
        mock_index_sources.fetch_russell1000_constituents.return_value = [
            {"ticker": "AAPL", "company_name": "Apple Inc.", "sector": "Tech"}
        ]
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [("AAPL",)]

        construct_universe.sync_index_universe(conn, include_sp500=False, include_russell1000=True)

        backfill_calls = [c for c in cursor.execute.call_args_list if "UPDATE universe SET cik" in c[0][0]]
        self.assertEqual(len(backfill_calls), 0)


def _constituents(count):
    return [
        {"ticker": f"T{i:03d}", "company_name": f"Company {i}", "sector": "Tech", "cik": None}
        for i in range(count)
    ]


def _write_statements(cursor):
    """Every statement sent to the database except plain reads."""
    statements = [" ".join(c[0][0].split()) for c in cursor.execute.call_args_list]
    return [s for s in statements if not s.startswith("SELECT")]


def _removed_tickers(cursor):
    return [
        c[0][1][0] for c in cursor.execute.call_args_list
        if "UPDATE universe SET is_active = FALSE" in c[0][0]
    ]


def _history_rows(cursor):
    """(ticker, change type, detected_by) for each universe_changes row written."""
    return [
        (c[0][1][0], "removed" if "'removed'" in c[0][0] else "added", c[0][1][-2])
        for c in cursor.execute.call_args_list if "INSERT INTO universe_changes" in c[0][0]
    ]


@patch("src.universe.construct_universe.index_sources")
class TestSyncRefusesSuspectConstituentList(unittest.TestCase):
    """The fetchers return [] on failure instead of raising, so the sync has
    to tell "the download failed" apart from "these stocks left the index"."""

    ACTIVE = 503  # real size of the S&P 500 list; removal limit is 5% = 25

    def _conn_with_active(self, count):
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [(row["ticker"],) for row in _constituents(count)]
        return conn, cursor

    def test_failed_sp500_fetch_aborts_without_writing(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = []
        conn, cursor = self._conn_with_active(self.ACTIVE)

        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "S&P 500"):
            construct_universe.sync_index_universe(conn)

        self.assertEqual(_write_statements(cursor), [])

    def test_partial_sp500_list_aborts_without_writing(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(40)
        conn, cursor = self._conn_with_active(self.ACTIVE)

        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "463 of 503"):
            construct_universe.sync_index_universe(conn)

        self.assertEqual(_write_statements(cursor), [])

    def test_normal_index_turnover_is_still_applied(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE - 3)
        conn, cursor = self._conn_with_active(self.ACTIVE)

        result = construct_universe.sync_index_universe(conn)

        self.assertEqual(result["removed"], 3)
        self.assertCountEqual(_removed_tickers(cursor), ["T500", "T501", "T502"])

    def test_removal_limit_boundary(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE - 25)
        conn, _ = self._conn_with_active(self.ACTIVE)
        self.assertEqual(construct_universe.sync_index_universe(conn)["removed"], 25)

        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE - 26)
        conn, cursor = self._conn_with_active(self.ACTIVE)
        with self.assertRaises(construct_universe.UniverseSyncAborted):
            construct_universe.sync_index_universe(conn)
        self.assertEqual(_write_statements(cursor), [])

    def test_override_allows_a_genuine_large_removal(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(400)
        conn, cursor = self._conn_with_active(self.ACTIVE)

        result = construct_universe.sync_index_universe(conn, allow_large_removal=True)

        self.assertEqual(result["removed"], 103)
        self.assertEqual(len(_removed_tickers(cursor)), 103)

    def test_override_never_accepts_an_empty_list(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = []
        conn, cursor = self._conn_with_active(self.ACTIVE)

        with self.assertRaises(construct_universe.UniverseSyncAborted):
            construct_universe.sync_index_universe(conn, allow_large_removal=True)

        self.assertEqual(_write_statements(cursor), [])

    def test_first_sync_into_empty_universe_works(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE)
        conn, _ = self._conn_with_active(0)
        result = construct_universe.sync_index_universe(conn)
        self.assertEqual((result["added"], result["removed"]), (self.ACTIVE, 0))

    def test_empty_russell_list_adds_but_never_removes(self, mock_index_sources):
        # Russell 1000 is documented as best-effort, so an empty result must
        # not block the S&P 500 update, but nothing can be judged as removed.
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(5) + [
            {"ticker": "NEW", "company_name": "New Co", "sector": "Tech", "cik": None}
        ]
        mock_index_sources.fetch_russell1000_constituents.return_value = []
        conn, cursor = self._conn_with_active(8)

        result = construct_universe.sync_index_universe(conn, include_russell1000=True)

        self.assertEqual((result["added"], result["removed"], result["removals_skipped"]), (1, 0, 3))
        self.assertEqual(_removed_tickers(cursor), [])
        upserted = [
            c[0][1][0] for c in cursor.execute.call_args_list if "INSERT INTO universe (" in c[0][0]
        ]
        self.assertCountEqual(upserted, ["T000", "T001", "T002", "T003", "T004", "NEW"])
        logged = [
            (c[0][1][0], "'added'" in c[0][0]) for c in cursor.execute.call_args_list
            if "INSERT INTO universe_changes" in c[0][0]
        ]
        self.assertEqual(logged, [("NEW", True)])

    def test_no_constituents_from_any_source_aborts(self, mock_index_sources):
        mock_index_sources.fetch_russell1000_constituents.return_value = []
        for include_russell1000 in (True, False):
            with self.subTest(include_russell1000=include_russell1000):
                conn, cursor = self._conn_with_active(self.ACTIVE)
                with self.assertRaises(construct_universe.UniverseSyncAborted):
                    construct_universe.sync_index_universe(
                        conn, include_sp500=False, include_russell1000=include_russell1000
                    )
                self.assertEqual(_write_statements(cursor), [])

    def test_full_size_list_of_wrong_tickers_aborts(self, mock_index_sources):
        # Right length, wrong contents, e.g. a different table on the page.
        # Comparing list sizes alone would let this through.
        mock_index_sources.fetch_sp500_constituents.return_value = [
            {"ticker": f"X{i:03d}"} for i in range(self.ACTIVE)
        ]
        conn, cursor = self._conn_with_active(self.ACTIVE)
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "503 of 503"):
            construct_universe.sync_index_universe(conn)
        self.assertEqual(_write_statements(cursor), [])

    def test_repeated_rows_do_not_hide_a_short_list(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(100) * 6
        conn, cursor = self._conn_with_active(self.ACTIVE)
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "403 of 503"):
            construct_universe.sync_index_universe(conn)
        self.assertEqual(_write_statements(cursor), [])

    def test_limit_where_the_floor_hands_over_to_the_percentage(self, mock_index_sources):
        # 5% of 20 is 1, which would block ordinary changes without the floor.
        # 5% of 119 is 5.95 and rounds down to the floor of 5; 5% of 120 is 6.
        for active, limit in ((20, 5), (119, 5), (120, 6)):
            with self.subTest(active=active):
                mock_index_sources.fetch_sp500_constituents.return_value = _constituents(active - limit)
                conn, _ = self._conn_with_active(active)
                self.assertEqual(construct_universe.sync_index_universe(conn)["removed"], limit)

                mock_index_sources.fetch_sp500_constituents.return_value = _constituents(active - limit - 1)
                conn, cursor = self._conn_with_active(active)
                with self.assertRaises(construct_universe.UniverseSyncAborted):
                    construct_universe.sync_index_universe(conn)
                self.assertEqual(_write_statements(cursor), [])

    def test_large_addition_is_not_blocked(self, mock_index_sources):
        # Loading Russell 1000 for the first time adds hundreds of names.
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE)
        mock_index_sources.fetch_russell1000_constituents.return_value = _constituents(1000)
        conn, _ = self._conn_with_active(self.ACTIVE)
        result = construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual((result["added"], result["removed"]), (497, 0))

    def test_two_complete_lists_are_judged_together(self, mock_index_sources):
        # Only T009 is missing from both lists.
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(5)
        mock_index_sources.fetch_russell1000_constituents.return_value = _constituents(9)[5:]
        conn, cursor = self._conn_with_active(10)
        result = construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual((result["removed"], result["removals_skipped"]), (1, 0))
        self.assertEqual(_removed_tickers(cursor), ["T009"])

    def test_failed_sp500_fetch_aborts_even_if_russell_loaded(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = []
        mock_index_sources.fetch_russell1000_constituents.return_value = _constituents(self.ACTIVE)
        conn, cursor = self._conn_with_active(self.ACTIVE)
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "S&P 500"):
            construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual(_write_statements(cursor), [])

    def test_leaving_out_an_index_synced_earlier_says_what_to_do(self, mock_index_sources):
        # Known limitation: `universe` doesn't record which index a ticker came
        # from, so an S&P-only run after a Russell 1000 load looks like a mass
        # removal. The error has to name both ways forward.
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE)
        conn, cursor = self._conn_with_active(1000)
        with self.assertRaises(construct_universe.UniverseSyncAborted) as caught:
            construct_universe.sync_index_universe(conn)
        self.assertIn("--include-russell1000", str(caught.exception))
        self.assertIn("--allow-large-removal", str(caught.exception))
        self.assertEqual(_write_statements(cursor), [])

    def test_override_still_removes_nothing_when_russell_list_is_empty(self, mock_index_sources):
        # The override means "this list is right", not "ignore a missing one".
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE)
        mock_index_sources.fetch_russell1000_constituents.return_value = []
        conn, cursor = self._conn_with_active(1000)
        result = construct_universe.sync_index_universe(
            conn, include_russell1000=True, allow_large_removal=True
        )
        self.assertEqual((result["removed"], result["removals_skipped"]), (0, 497))
        self.assertEqual(_removed_tickers(cursor), [])

    def test_unchanged_list_leaves_history_empty(self, mock_index_sources):
        mock_index_sources.fetch_sp500_constituents.return_value = _constituents(self.ACTIVE)
        conn, cursor = self._conn_with_active(self.ACTIVE)
        result = construct_universe.sync_index_universe(conn)
        self.assertEqual((result["added"], result["removed"]), (0, 0))
        self.assertEqual(_history_rows(cursor), [])
        self.assertEqual(_removed_tickers(cursor), [])


def _response(text):
    response = MagicMock(text=text, status_code=200, headers={"Content-Type": "text/html"})
    response.raise_for_status.return_value = None
    return response


def _sp500_page(count, symbol_header="Symbol"):
    rows = "".join(f"<tr><td>T{i:03d}</td><td>Company {i}</td></tr>" for i in range(count))
    return (
        f'<table id="constituents"><tr><th>{symbol_header}</th><th>Security</th></tr>{rows}</table>'
    )


def _russell_csv(numbers):
    rows = "".join(f"T{i:03d},Company {i},Tech,Equity\n" for i in numbers)
    return f"Fund Name,iShares\n\nTicker,Name,Sector,Asset Class\n{rows}"


@patch("src.universe.index_sources.requests.get")
class TestSyncWithRealFetchers(unittest.TestCase):
    """Only the HTTP call is faked here, so these cover the hand-off that let
    a failed download look like an empty index."""

    ACTIVE = 503

    def _conn(self):
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [(row["ticker"],) for row in _constituents(self.ACTIVE)]
        return conn, cursor

    def test_bad_wikipedia_responses_abort(self, mock_get):
        # A usable body, so the status code is the only sign of trouble.
        server_error = _response(_sp500_page(self.ACTIVE))
        server_error.raise_for_status.side_effect = requests.HTTPError("503 Server Error")
        bad_responses = {
            "site unreachable": requests.ConnectionError("unreachable"),
            "timeout": requests.Timeout("timed out"),
            "server error": server_error,
            "page without a table": _response("<html><body>Down for maintenance</body></html>"),
            "renamed ticker column": _response(_sp500_page(self.ACTIVE, symbol_header="Listing")),
            "page cut off part way": _response(_sp500_page(self.ACTIVE)[:3000]),
        }
        for name, response in bad_responses.items():
            with self.subTest(name):
                mock_get.side_effect = [response]
                conn, cursor = self._conn()
                with self.assertRaises(construct_universe.UniverseSyncAborted):
                    construct_universe.sync_index_universe(conn)
                self.assertEqual(_write_statements(cursor), [])

    def test_blocked_ishares_page_removes_nothing(self, mock_get):
        # iShares answers bots with its normal website instead of the CSV.
        mock_get.side_effect = [_response(_sp500_page(500)), _response("<html>iShares</html>")]
        conn, cursor = self._conn()
        result = construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual((result["removed"], result["removals_skipped"]), (0, 3))
        self.assertEqual(_removed_tickers(cursor), [])

    def test_wrong_table_on_the_page_aborts(self, mock_get):
        # If the table id changes, the fetcher takes the first wikitable it
        # finds, which could be the page's list of recent index changes.
        recent_changes = _sp500_page(20, symbol_header="Ticker").replace(
            'id="constituents"', 'class="wikitable" id="changes"'
        )
        mock_get.side_effect = [_response(recent_changes)]
        conn, cursor = self._conn()
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "483 of 503"):
            construct_universe.sync_index_universe(conn)
        self.assertEqual(_write_statements(cursor), [])

    def test_renamed_table_id_still_syncs(self, mock_get):
        page = _sp500_page(500).replace('id="constituents"', 'class="wikitable" id="members"')
        mock_get.side_effect = [_response(page)]
        conn, _ = self._conn()
        self.assertEqual(construct_universe.sync_index_universe(conn)["removed"], 3)

    def test_share_class_dot_is_not_seen_as_a_change(self, mock_get):
        # Wikipedia writes BRK.B; the database stores BRK-B.
        mock_get.side_effect = [_response(_sp500_page(1).replace("T000", "BRK.B"))]
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [("BRK-B",)]
        result = construct_universe.sync_index_universe(conn)
        self.assertEqual((result["added"], result["removed"]), (0, 0))

    def test_russell_timeout_still_applies_sp500_additions(self, mock_get):
        mock_get.side_effect = [_response(_sp500_page(504)), requests.Timeout("timed out")]
        conn, cursor = self._conn()
        result = construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual((result["added"], result["removed"]), (1, 0))
        self.assertEqual(_history_rows(cursor), [("T503", "added", "cron")])

    def test_cut_off_russell_file_aborts(self, mock_get):
        # Not empty, so only the size limit can catch it.
        mock_get.side_effect = [_response(_sp500_page(503)), _response(_russell_csv(range(503, 600)))]
        conn, cursor = _fake_conn()
        cursor.fetchall.return_value = [(row["ticker"],) for row in _constituents(1000)]
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, "400 of 1000"):
            construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual(_write_statements(cursor), [])

    def test_russell_file_with_no_stocks_counts_as_empty(self, mock_get):
        cash_only = "Ticker,Name,Sector,Asset Class\nCASH,Cash Component,Cash,Cash\n"
        mock_get.side_effect = [_response(_sp500_page(500)), _response(cash_only)]
        conn, _ = self._conn()
        result = construct_universe.sync_index_universe(conn, include_russell1000=True)
        self.assertEqual((result["removed"], result["removals_skipped"]), (0, 3))


@patch("src.universe.construct_universe.index_sources")
class TestSyncOnRealTables(unittest.TestCase):
    """Runs the actual SQL (see universe_db.py), to check what is stored
    rather than which statements were sent."""

    ACTIVE = 503

    def _sync(self, db, mock_index_sources, sp500, russell=None, **kwargs):
        """`sp500` and `russell` are tickers, or a count of T000, T001, ..."""
        def rows(tickers):
            if isinstance(tickers, int):
                return _constituents(tickers)
            return [{"ticker": t, "company_name": f"{t} Inc", "sector": "Tech"} for t in tickers]

        mock_index_sources.fetch_sp500_constituents.return_value = rows(sp500)
        mock_index_sources.fetch_russell1000_constituents.return_value = rows(russell or [])
        return construct_universe.sync_index_universe(
            db, include_russell1000=russell is not None, **kwargs
        )

    def _tickers(self, start, stop):
        return [f"T{i:03d}" for i in range(start, stop)]

    def _assert_aborts_unchanged(self, db, *args, **kwargs):
        before = db.snapshot()
        with self.assertRaises(construct_universe.UniverseSyncAborted):
            self._sync(db, *args, **kwargs)
        self.assertEqual(db.changes_since(before), [])

    def test_bad_lists_leave_every_row_as_it_was(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, self.ACTIVE))
        for name, tickers in {"empty": [], "partial": 40, "wrong": self._tickers(600, 999)}.items():
            with self.subTest(name):
                self._assert_aborts_unchanged(db, mock_index_sources, tickers)

    def test_history_after_an_outage_holds_only_the_real_changes(self, mock_index_sources):
        # Good month, two failed months, good month. Before the guard this
        # left 503 false removals and 503 false additions behind.
        db = UniverseDb(self._tickers(0, self.ACTIVE))
        self._sync(db, mock_index_sources, self._tickers(1, 504))
        self._assert_aborts_unchanged(db, mock_index_sources, [])
        self._assert_aborts_unchanged(db, mock_index_sources, [])
        self._sync(db, mock_index_sources, self._tickers(2, 505))

        self.assertEqual(db.active(), set(self._tickers(2, 505)))
        self.assertEqual(
            db.history(),
            [("T503", "added"), ("T000", "removed"), ("T504", "added"), ("T001", "removed")],
        )

    def test_history_records_exactly_the_real_changes(self, mock_index_sources):
        # T000 and T001 stay, so they must not be logged.
        db = UniverseDb(["T000", "T001", "GONE"])
        with patch("src.universe.construct_universe.date") as mock_date:
            mock_date.today.return_value = date(2027, 1, 2)
            self._sync(db, mock_index_sources, ["T000", "T001", "BIG"], russell=["SMALL"], run_type="manual")
        rows = db.query(
            "SELECT ticker, change_type, CAST(change_date AS TEXT), source_index, detected_by FROM universe_changes"
        )
        self.assertCountEqual(rows, [
            ("BIG", "added", "2027-01-02", "sp500", "manual"),
            ("SMALL", "added", "2027-01-02", "russell1000", "manual"),
            ("GONE", "removed", "2027-01-02", None, "manual"),
        ])

    def test_removed_stock_is_kept_but_switched_off(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, 5))
        self._sync(db, mock_index_sources, 4)
        self.assertEqual(
            db.query("SELECT company_name, sector, is_active FROM universe WHERE ticker = 'T004'"),
            [("T004 Inc", "Tech", 0)],
        )

    def test_returning_stock_is_switched_back_on(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, 5))
        self._sync(db, mock_index_sources, 4)
        self._sync(db, mock_index_sources, 5)
        self.assertEqual(db.active(), set(self._tickers(0, 5)))
        self.assertEqual(db.history(), [("T004", "removed"), ("T004", "added")])

    def test_stock_already_switched_off_is_not_removed_again(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, 5))
        self._sync(db, mock_index_sources, 4)
        self._sync(db, mock_index_sources, 4)
        self.assertEqual(db.history(), [("T004", "removed")])

    def test_manual_stock_survives_syncs_it_is_missing_from(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, 5))
        db.add(["MANUAL"], source="manual")
        self._sync(db, mock_index_sources, 4)
        self._sync(db, mock_index_sources, 2, allow_large_removal=True)
        self.assertIn("MANUAL", db.active())
        self.assertNotIn("MANUAL", [ticker for ticker, _ in db.history()])

    def test_manual_and_inactive_stocks_do_not_raise_the_limit(self, mock_index_sources):
        # 20 active index stocks allow 5 removals. Counting all 1,020 rows
        # would allow 51 and let this short list through.
        db = UniverseDb(self._tickers(0, 20))
        db.add([f"M{i}" for i in range(500)], source="manual")
        db.add([f"OLD{i}" for i in range(500)], is_active=False)
        self._assert_aborts_unchanged(db, mock_index_sources, 14)
        # Nor are they candidates for removal, or this would abort too.
        self.assertEqual(self._sync(db, mock_index_sources, 15)["removed"], 5)

    def test_details_missing_from_the_list_do_not_erase_stored_ones(self, mock_index_sources):
        db = UniverseDb(["T000"])
        mock_index_sources.fetch_sp500_constituents.return_value = [
            {"ticker": "T000", "company_name": None, "sector": None, "cik": None}
        ]
        construct_universe.sync_index_universe(db)
        self.assertEqual(db.query("SELECT company_name, sector FROM universe"), [("T000 Inc", "Tech")])

    def test_empty_russell_list_still_updates_stored_details(self, mock_index_sources):
        db = UniverseDb(["T000", "T001"])
        mock_index_sources.fetch_sp500_constituents.return_value = [
            {"ticker": "T000", "company_name": "New Name", "sector": "Energy", "cik": "0000000001"}
        ]
        mock_index_sources.fetch_russell1000_constituents.return_value = []
        construct_universe.sync_index_universe(db, include_russell1000=True)
        self.assertEqual(
            db.query("SELECT company_name, sector, cik, is_active FROM universe ORDER BY ticker"),
            [("New Name", "Energy", "0000000001", 1), ("T001 Inc", "Tech", None, 1)],
        )

    def test_database_error_part_way_through_undoes_everything(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, 5))
        db.fail_when_logging("removed")
        before = db.snapshot()
        with self.assertRaisesRegex(Exception, "disk full"):
            self._sync(db, mock_index_sources, ["T000", "T001", "T002", "T003", "NEW"])
        self.assertEqual(db.changes_since(before), [])

    def test_override_removes_and_logs_every_missing_stock(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, self.ACTIVE))
        self._sync(db, mock_index_sources, 400, allow_large_removal=True)
        self.assertEqual(db.active(), set(self._tickers(0, 400)))
        self.assertCountEqual(db.history(), [(t, "removed") for t in self._tickers(400, self.ACTIVE)])

    def test_override_does_not_carry_over_to_the_next_sync(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, self.ACTIVE))
        self._sync(db, mock_index_sources, 400, allow_large_removal=True)
        self._assert_aborts_unchanged(db, mock_index_sources, 300)
        self.assertEqual(self._sync(db, mock_index_sources, 398)["removed"], 2)

    def test_following_the_error_message_fixes_a_left_out_index(self, mock_index_sources):
        db = UniverseDb()
        self._sync(db, mock_index_sources, self.ACTIVE, russell=1000)
        self._assert_aborts_unchanged(db, mock_index_sources, self.ACTIVE)
        result = self._sync(db, mock_index_sources, self.ACTIVE, russell=999)
        self.assertEqual((result["added"], result["removed"]), (0, 1))
        self.assertEqual(len(db.active()), 999)

    def test_moving_between_indexes_is_not_a_removal(self, mock_index_sources):
        db = UniverseDb()
        self._sync(db, mock_index_sources, ["BIG", "MID"], russell=["SMALL"])
        before = db.history()
        self._sync(db, mock_index_sources, ["BIG"], russell=["SMALL", "MID"])
        self.assertEqual(db.active(), {"BIG", "MID", "SMALL"})
        self.assertEqual(db.history(), before)

    def test_stock_in_both_lists_keeps_the_russell_label(self, mock_index_sources):
        db = UniverseDb()
        self._sync(db, mock_index_sources, ["BOTH"], russell=["BOTH"])
        self.assertEqual(db.query("SELECT source_index FROM universe_changes"), [("russell1000",)])

    def test_only_the_requested_index_is_downloaded(self, mock_index_sources):
        db = UniverseDb(["T000"])
        self._sync(db, mock_index_sources, 1)
        mock_index_sources.fetch_russell1000_constituents.assert_not_called()

        mock_index_sources.reset_mock()
        self._sync(db, mock_index_sources, 1, russell=1, include_sp500=False)
        mock_index_sources.fetch_sp500_constituents.assert_not_called()

    def test_error_states_the_limit(self, mock_index_sources):
        db = UniverseDb(self._tickers(0, self.ACTIVE))
        with self.assertRaisesRegex(construct_universe.UniverseSyncAborted, r"26 of 503 .*\(limit 25\)"):
            self._sync(db, mock_index_sources, self.ACTIVE - 26)

    def test_result_counts_each_fetched_stock_once(self, mock_index_sources):
        result = self._sync(UniverseDb(["T000"]), mock_index_sources, 5, russell=8)
        self.assertEqual(result["total_fetched"], 8)

    def test_history_gives_a_reason_for_each_change(self, mock_index_sources):
        db = UniverseDb(["OLD"])
        self._sync(db, mock_index_sources, ["NEW"])
        self.assertEqual(
            dict(db.query("SELECT ticker, reason FROM universe_changes")),
            {"NEW": "index constituent sync", "OLD": "dropped from index constituent list"},
        )

    def test_added_date_is_set_once(self, mock_index_sources):
        db = UniverseDb()
        for day in (date(2027, 1, 2), date(2027, 2, 2)):
            with patch("src.universe.construct_universe.date") as mock_date:
                mock_date.today.return_value = day
                self._sync(db, mock_index_sources, 1)
        self.assertEqual(db.query("SELECT CAST(added_date AS TEXT) FROM universe"), [("2027-01-02",)])

    def test_sync_leaves_the_exchange_alone(self, mock_index_sources):
        # Neither index list has an exchange, so a sync must not blank it.
        db = UniverseDb()
        construct_universe.upload_manual_tickers(db, [{"ticker": "T000", "exchange": "NYSE"}])
        self._sync(db, mock_index_sources, 1)
        self.assertEqual(db.query("SELECT exchange FROM universe"), [("NYSE",)])


if __name__ == "__main__":
    unittest.main()
