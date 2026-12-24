"""Offline comparison tests plus an opt-in PostgreSQL test with temporary tables."""

import os
import unittest
from datetime import date, timedelta
from decimal import Decimal

import psycopg2
from flask import render_template
from psycopg2.extras import RealDictCursor

from src.gui import create_app
from src.gui.signals import _compare, get_signals

TODAY = date(2026, 1, 16)


def snapshot(days_ago, tickers, model="v1"):
    return [
        {
            "ticker": t,
            "score_date": TODAY - timedelta(days=days_ago),
            "model_version": model,
            "p_outperform": Decimal(100 - i) / 100,
        }
        for i, t in enumerate(tickers)
    ]


class SignalComparison(unittest.TestCase):
    def test_empty_and_first_day_never_invent_movements(self):
        empty = _compare([], TODAY)
        self.assertEqual(empty["rows"], [])
        self.assertIsNone(empty["current_date"])
        first = _compare(snapshot(0, "ABCDEFGHIJK"), TODAY)
        self.assertEqual(first["current_count"], 11)
        self.assertEqual(len(first["rows"]), 10)
        for metric in ["retention", "entrants", "exits"]:
            self.assertIsNone(first[metric])
        self.assertTrue(all(r["change"] is None for r in first["rows"]))

    def test_two_replacements_and_five_observation_history(self):
        records = snapshot(0, "LKABCDEFGHIJ")
        for age in range(1, 5):
            records.extend(snapshot(age, "ABCDEFGHIJKL"))
        result = _compare(records, TODAY)
        self.assertEqual(result["warnings"], [])
        self.assertEqual((result["entrants"], result["exits"], result["retention"]), (2, 2, 80))
        rows = {r["ticker"]: r for r in result["rows"]}
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows["L"]["history"], [1, 12, 12, 12, 12])
        self.assertEqual(rows["L"]["change"], 11)
        self.assertEqual(rows["L"]["status"], "entered")
        self.assertEqual(rows["L"]["appearances"], 1)
        self.assertEqual(rows["L"]["observations"], 5)
        self.assertEqual(rows["I"]["status"], "exited")
        self.assertEqual(rows["I"]["change"], -2)
        self.assertEqual(rows["F"]["status"], "retained")

    def test_short_lists_and_missing_tickers(self):
        result = _compare(snapshot(0, "XY") + snapshot(1, "XZA"), TODAY)
        self.assertAlmostEqual(result["retention"], 100 / 3)
        self.assertEqual((result["entrants"], result["exits"]), (1, 2))
        y, z = result["rows"][1:3]
        self.assertEqual(y["history"], [2, None])
        self.assertEqual(y["observations"], 1)
        self.assertEqual(z["status"], "unavailable")
        self.assertIsNone(z["change"])
        self.assertIsNone(z["score"])
        self.assertTrue(result["warnings"])

    def test_unusable_day_is_not_replaced_with_an_older_day(self):
        invalid = snapshot(0, "ABCDE")
        for row, value in zip(invalid, [None, Decimal("NaN"), Decimal("Infinity"), -1, 2]):
            row["p_outperform"] = value
        result = _compare(invalid + snapshot(1, "A") + snapshot(2, "A"), TODAY)
        self.assertEqual(result["current_count"], 0)
        self.assertEqual(result["current_date"], TODAY)
        self.assertIsNone(result["retention"])
        self.assertTrue(any("invalid" in w for w in result["warnings"]))

    def test_model_changes_staleness_and_gaps(self):
        result = _compare(
            snapshot(5, "A", "v2") + snapshot(11, "A") + snapshot(12, "A", None), TODAY
        )
        for phrase in ["versions changed", "missing or mixed", "calendar days old", "gap"]:
            self.assertTrue(any(phrase in w for w in result["warnings"]))


@unittest.skipUnless(os.getenv("QUANT_TEST_DSN"), "requires disposable PostgreSQL")
class SignalQuery(unittest.TestCase):
    def test_one_completed_snapshot_per_day_ties_and_five_date_limit(self):
        conn = psycopg2.connect(os.environ["QUANT_TEST_DSN"], cursor_factory=RealDictCursor)
        self.addCleanup(conn.close)
        with conn.cursor() as cur:
            cur.execute("""
                SET LOCAL search_path TO pg_temp;
                CREATE TEMP TABLE job_runs(run_id text, stage text, start_time timestamptz, status text);
                CREATE TEMP TABLE ml_rankings(
                    score_date date, run_id text, ticker text, p_outperform numeric, model_version text
                );
                INSERT INTO job_runs VALUES
                    ('old','ml_ranking','2020-01-01','complete'),
                    ('new','ml_ranking','2020-01-02','complete'),
                    ('bad','ml_ranking','2020-01-03','failed'),
                    ('other','risk_sizing','2020-01-04','complete');
                INSERT INTO ml_rankings VALUES
                    ('2020-01-10','old','OLD',1,'v0'),
                    ('2020-01-10','new','B',0.5,'v1'),
                    ('2020-01-10','new','A',0.5,'v1'),
                    ('2020-01-11','bad','FAILED',1,'v1'),
                    ('2020-01-12','other','OTHER',1,'v1'),
                    ('2999-01-01','new','FUTURE',1,'v1');
                INSERT INTO ml_rankings
                    SELECT DATE '2020-01-10' - n, 'old', 'A', 0.6, 'v0'
                    FROM generate_series(1, 7) n;
            """)
        result = get_signals(conn)
        self.assertEqual(result["dates"], [date(2020, 1, i) for i in range(10, 5, -1)])
        self.assertEqual([r["ticker"] for r in result["rows"]], ["A", "B"])
        self.assertEqual(result["rows"][0]["history"], [1] * 5)

    def test_dashboard_history_and_period_returns(self):
        from src.gui.queries import get_nav_history, get_trailing_returns

        conn = psycopg2.connect(os.environ["QUANT_TEST_DSN"], cursor_factory=RealDictCursor)
        self.addCleanup(conn.close)
        with conn.cursor() as cur:
            cur.execute("""
                SET LOCAL search_path TO pg_temp;
                CREATE TEMP TABLE portfolio_snapshots (
                    snapshot_date date, total_nav numeric, cumulative_return_pct numeric
                );
            """)
            self.assertFalse(any(r["has_history"] for r in get_trailing_returns(conn)))
            cur.execute("""
                INSERT INTO portfolio_snapshots VALUES
                    ('2025-05-01', 0, -100),
                    ('2025-09-30', 100, 0),
                    ('2025-11-30', 110, 10),
                    ('2026-01-01', 121, 21);
            """)
        self.assertEqual(get_nav_history(conn)[0], ["2025-05-01", 0.0])
        rows = get_trailing_returns(conn)
        self.assertEqual(rows[0]["start_date"], date(2025, 11, 30))
        self.assertEqual(rows[0]["portfolio_return_pct"], 10)
        self.assertEqual(rows[1]["portfolio_return_pct"], 21)
        self.assertFalse(rows[2]["has_history"])


class SignalPanel(unittest.TestCase):
    def test_empty_and_sparse_history_render_without_false_movement(self):

        app = create_app()
        with app.test_request_context("/"):
            empty = render_template("_signals.html", signals=_compare([], TODAY))
            self.assertIn("No completed rankings", empty)
            first = render_template("_signals.html", signals=_compare(snapshot(0, "A"), TODAY))
            self.assertNotIn('data-show="in"', first)
            self.assertIn("1 / 1", first)
            partial = _compare(snapshot(0, "AB") + snapshot(1, "BC"), TODAY)
            rendered = render_template("_signals.html", signals=partial)
            self.assertIn("Not ranked", rendered)
            self.assertIn("50%", rendered)
            self.assertIn("without a score on both dates", rendered)

    def test_decimal_scores_round_without_binary_float_conversion(self):

        records = snapshot(0, "A") + snapshot(1, "A")
        records[0]["p_outperform"] = Decimal("0.25015")
        records[1]["p_outperform"] = Decimal("0.25")
        with create_app().test_request_context("/"):
            panel = render_template("_signals.html", signals=_compare(records, TODAY))
        self.assertIn("25.02%", panel)
        self.assertIn("+0.02 percentage points", panel)

    def test_retention_when_every_stock_qualifies(self):

        ranks = _compare(snapshot(0, "ABCDEFGHIJ") + snapshot(1, "JIHGFEDCBA"), TODAY)
        with create_app().test_request_context("/"):
            panel = render_template("_signals.html", signals=ranks)
        self.assertEqual(ranks["retention"], 100)
        self.assertIn("Every ranked stock qualified", panel)

    def test_retention_cannot_hide_falling_coverage(self):

        ranks = _compare(snapshot(0, "ABCDEFGHIJ") + snapshot(1, "ABCDEFGHIJKLMNOPQR"), TODAY)
        with create_app().test_request_context("/"):
            panel = render_template("_signals.html", signals=ranks)
        self.assertIn("100%", panel)
        self.assertIn("Coverage changed", panel)
        self.assertIn("10 stocks ranked", panel)
        self.assertIn("compared with 18", panel)


class RankAttribution(unittest.TestCase):
    """Check the explanation independently of the display and database."""

    def test_equal_universe_sizes_can_hide_a_replacement(self):
        before = snapshot(1, "ABCDEFGHIJKL")
        after = [dict(r, score_date=TODAY) for r in before[1:]]
        after.append(dict(after[-1], ticker="Z", p_outperform=Decimal("0.1")))
        result = _compare(after + before, TODAY)
        self.assertEqual((result["shared"], result["added"], result["removed"]), (11, 1, 1))
        rows = {r["ticker"]: r for r in result["rows"]}
        k = rows["K"]
        self.assertEqual((k["previous_rank"], k["current_rank"]), (11, 10))
        self.assertEqual((k["peer_change"], k["coverage_change"], k["score_delta"]), (0, 1, 0))
        self.assertIsNone(rows["A"]["peer_change"])
        self.assertIsNone(rows["A"]["coverage_change"])

        with create_app().test_request_context("/"):
            panel = render_template("_signals.html", signals=result)
        self.assertIn("11 ranked on both dates", panel)
        self.assertIn("The entire move came from the change in coverage.", panel)
        self.assertIn("Model score unchanged.", panel)

    def test_flat_rank_can_hide_opposing_effects(self):
        result = _compare(snapshot(0, "XABC") + snapshot(1, "BACD"), TODAY)
        a = next(r for r in result["rows"] if r["ticker"] == "A")
        self.assertEqual((a["change"], a["peer_change"], a["coverage_change"]), (0, 1, -1))

    def test_model_switch_and_unknown_model_suppress_score_delta(self):
        for model in ("v2", None, ""):
            result = _compare(snapshot(0, "ABC", model) + snapshot(1, "BAC"), TODAY)
            self.assertIsNone(result["rows"][0]["score_delta"])
        stable = _compare(snapshot(0, "ABC") + snapshot(1, "BAC"), TODAY)
        self.assertEqual(stable["rows"][0]["score_delta"], Decimal("1.00"))

    def test_blank_versions_cannot_establish_a_match(self):
        records = snapshot(0, "AB", "  ") + snapshot(1, "BA", "  ")
        self.assertIsNone(_compare(records, TODAY)["rows"][0]["score_delta"])

    def test_tie_at_boundary_is_disclosed(self):
        tied = snapshot(0, "ABCDEFGHIJK")
        tied[10]["p_outperform"] = tied[9]["p_outperform"]
        result = _compare(tied, TODAY)
        self.assertIn("tie", " ".join(result["warnings"]).lower())
        self.assertEqual(result["rows"][-1]["ticker"], "J")

    def test_net_changes_match_independent_pairwise_count(self):
        from itertools import permutations

        before = "ABCDE"
        for after in permutations("ABCXY"):
            result = _compare(snapshot(0, after) + snapshot(1, before), TODAY)
            for row in result["rows"]:
                t = row["ticker"]
                if t not in "ABC":
                    continue
                old_ahead = set(before[: before.index(t)])
                new_ahead = set(after[: after.index(t)])
                peer = len(old_ahead & set(after)) - len(new_ahead & set(before))
                coverage = len(old_ahead - set(after)) - len(new_ahead - set(before))
                self.assertEqual((row["peer_change"], row["coverage_change"]), (peer, coverage))
                self.assertEqual(row["change"], peer + coverage)
