import unittest

from src.scoring.decile import sector_decile_rank


def _sector_map(tickers, sector="Tech"):
    return {t: sector for t in tickers}


class TestSectorDecileRank(unittest.TestCase):
    def test_known_distribution_produces_even_deciles(self):
        # 20 tickers in one sector, scores 1..20: each decile 1-10
        # should contain exactly 2 tickers, lowest score in decile 1,
        # highest in decile 10.
        tickers = [f"T{i:02d}" for i in range(20)]
        scores = {t: float(i + 1) for i, t in enumerate(tickers)}

        deciles = sector_decile_rank(scores, _sector_map(tickers))

        self.assertEqual(len(deciles), 20)
        for decile in range(1, 11):
            members = [t for t, d in deciles.items() if d == decile]
            self.assertEqual(len(members), 2, f"decile {decile}")
        self.assertEqual(deciles["T00"], 1)
        self.assertEqual(deciles["T19"], 10)
        # Monotonic: a higher score never gets a lower decile.
        ordered = [deciles[t] for t in tickers]
        self.assertEqual(ordered, sorted(ordered))

    def test_sector_isolation(self):
        # Tech scores are all far above Utilities scores. If ranking
        # were universe-wide, every Utilities ticker would be decile 1;
        # sector-relative ranking must still spread Utilities 1-10.
        tech = [f"T{i}" for i in range(10)]
        util = [f"U{i}" for i in range(10)]
        scores = {t: 100.0 + i for i, t in enumerate(tech)}
        scores.update({t: 1.0 + i for i, t in enumerate(util)})
        sectors = _sector_map(tech, "Tech")
        sectors.update(_sector_map(util, "Utilities"))

        deciles = sector_decile_rank(scores, sectors)

        self.assertEqual(sorted(deciles[t] for t in tech), list(range(1, 11)))
        self.assertEqual(sorted(deciles[u] for u in util), list(range(1, 11)))
        self.assertEqual(deciles["U9"], 10)  # best in *its* sector

    def test_missing_ticker_stays_missing_no_imputation(self):
        # Only tickers present in the input get a decile. A ticker in
        # the sector map but absent from scores (its factor is NULL)
        # must be absent from the result, not given a middle decile.
        tickers = [f"T{i}" for i in range(10)]
        scores = {t: float(i) for i, t in enumerate(tickers)}
        sectors = _sector_map(tickers + ["GHOST"])

        deciles = sector_decile_rank(scores, sectors)

        self.assertNotIn("GHOST", deciles)
        self.assertEqual(set(deciles), set(tickers))

    def test_ties_are_deterministic_and_input_order_independent(self):
        # All ten tickers tied on the same score. The documented rule
        # orders ties by ticker symbol, so the deciles are 1..10 in
        # alphabetical order -- and reversing the input dict changes
        # nothing.
        tickers = [f"T{i}" for i in range(10)]
        scores = {t: 5.0 for t in tickers}
        reversed_scores = dict(reversed(list(scores.items())))

        first = sector_decile_rank(scores, _sector_map(tickers))
        second = sector_decile_rank(reversed_scores, _sector_map(tickers))

        self.assertEqual(first, second)
        self.assertEqual(first, {t: i + 1 for i, t in enumerate(sorted(tickers))})

    def test_sector_with_fewer_than_two_scored_tickers_gets_no_decile(self):
        # Mirrors sector_zscore's n<2 rule: one ticker has no
        # cross-section to be ranked against.
        scores = {"SOLO": 42.0, "A": 1.0, "B": 2.0}
        sectors = {"SOLO": "Aerospace", "A": "Tech", "B": "Tech"}

        deciles = sector_decile_rank(scores, sectors)

        self.assertNotIn("SOLO", deciles)
        self.assertIn("A", deciles)
        self.assertIn("B", deciles)

    def test_empty_scores_returns_empty(self):
        self.assertEqual(sector_decile_rank({}, {}), {})

    def test_deciles_always_within_1_to_10(self):
        # Awkward sector size (7) that does not divide by 10: values
        # still stay in range and are non-decreasing in score.
        tickers = [f"T{i}" for i in range(7)]
        scores = {t: float(i * i) for i, t in enumerate(tickers)}

        deciles = sector_decile_rank(scores, _sector_map(tickers))

        self.assertTrue(all(1 <= d <= 10 for d in deciles.values()))
        ordered = [deciles[t] for t in tickers]
        self.assertEqual(ordered, sorted(ordered))


if __name__ == "__main__":
    unittest.main()
