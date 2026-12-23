"""Which model Stage 3 ranks with, and which tickers it ranks.

The fake database runs the same filter and ordering the SQL asks for, so
these check which rows win rather than the text of the query."""

import json
import pickle
import sys
import unittest
from datetime import date, datetime
from unittest.mock import MagicMock, patch

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import scripts.run_ml_ranking_cron as cron
from src.scoring.monthly_features import FEATURE_COLUMNS

PIPELINE = Pipeline([("classifier", LogisticRegression())]).fit(
    pd.DataFrame([[0.0] * 4, [1.0] * 4], columns=FEATURE_COLUMNS), [0, 1]
)
LIVE = ("live", date(2026, 12, 22), datetime(2026, 12, 22, 9))
RESEARCH = ("research-2025", date(2025, 3, 31), datetime(2026, 12, 23, 9))  # trained later, on older data
BEFORE_MIGRATION = ("old-row", None, datetime(2026, 11, 2, 9))


class FakeCursor:
    def __init__(self, models, scores):
        self.models, self.scores, self.inserted, self.result = models, scores, [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        if "FROM ml_models" in sql:
            assert "ORDER BY COALESCE(trained_as_of, trained_at::date) DESC, trained_at DESC" in " ".join(sql.split())
            as_of = lambda m: m[1] or m[2].date()
            eligible = [m for m in self.models if as_of(m) <= params[0]]
            eligible.sort(key=lambda m: (as_of(m), m[2]), reverse=True)
            self.result = [(m[0], pickle.dumps(PIPELINE), json.dumps(FEATURE_COLUMNS)) for m in eligible[:1]]
        elif "FROM factor_scores" in sql:
            dates = [d for _, d in self.scores if d <= params[0]]
            self.result = [(t,) for t, d in self.scores if dates and d == max(dates)]
        elif "INSERT INTO ml_rankings" in sql:
            self.inserted.append(params)

    def fetchone(self):
        return self.result[0] if self.result else None

    def fetchall(self):
        return self.result


def _rank(score_date, models, scores):
    cursor = FakeCursor(models, scores)
    conn = MagicMock()
    conn.cursor.return_value = cursor
    tickers = sorted({t for t, d in scores if d <= score_date})
    features = pd.DataFrame({"ticker": tickers, "month": score_date.replace(day=1)})
    for column in FEATURE_COLUMNS:
        features[column] = 0.5
    with patch.object(cron, "get_connection", return_value=conn), \
         patch.object(cron, "fetch_monthly_features", return_value=features), \
         patch.object(sys, "argv", ["run_ml_ranking_cron.py", "--score-date", score_date.isoformat()]):
        cron.main()
    return {row[0] for row in cursor.inserted}, {row[3] for row in cursor.inserted}


SCORES = [("AAA", date(2026, 12, 8)), ("GONE", date(2026, 12, 8)), ("AAA", date(2026, 12, 22))]


class TestModelChoice(unittest.TestCase):
    def test_research_retrain_does_not_take_over_live_ranking(self):
        _, versions = _rank(date(2026, 12, 23), [LIVE, RESEARCH], SCORES)
        self.assertEqual(versions, {"live"})

    def test_past_date_is_not_ranked_by_a_later_model(self):
        scores = [("AAA", date(2025, 6, 2))]
        _, versions = _rank(date(2025, 6, 3), [LIVE, RESEARCH], scores)
        self.assertEqual(versions, {"research-2025"})

    def test_no_model_old_enough_is_an_error_not_a_fallback(self):
        with self.assertRaises(SystemExit):
            _rank(date(2024, 6, 3), [LIVE, RESEARCH], [("AAA", date(2024, 6, 3))])

    def test_rows_from_before_the_migration_use_trained_at(self):
        _, versions = _rank(date(2026, 12, 23), [BEFORE_MIGRATION, RESEARCH], SCORES)
        self.assertEqual(versions, {"old-row"})


class TestRemovedStocks(unittest.TestCase):
    def test_stock_removed_mid_month_is_not_ranked(self):
        tickers, _ = _rank(date(2026, 12, 23), [LIVE], SCORES)
        self.assertEqual(tickers, {"AAA"})

    def test_it_is_still_ranked_for_dates_before_it_left(self):
        early = ("early", date(2026, 12, 1), datetime(2026, 12, 1, 9))
        tickers, _ = _rank(date(2026, 12, 9), [early], SCORES)
        self.assertEqual(tickers, {"AAA", "GONE"})


if __name__ == "__main__":
    unittest.main()
