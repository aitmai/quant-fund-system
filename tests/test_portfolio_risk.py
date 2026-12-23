import unittest

import numpy as np
import pandas as pd

from src.risk import portfolio_risk as risk

DAYS = 120
rng = np.random.default_rng(7)
MARKET = pd.Series(rng.normal(0, 0.01, DAYS), name="SPY")
NOISE = pd.Series(rng.normal(0, 0.01, DAYS))


def frame(**columns):
    return pd.DataFrame(columns)


class TestVolatility(unittest.TestCase):
    def test_cash_scales_a_single_holding_down(self):
        vol = risk.portfolio_volatility_pct(frame(A=MARKET), {"A": 0.5})
        self.assertAlmostEqual(vol, 0.5 * MARKET.std() * np.sqrt(252) * 100)

    def test_perfect_hedge_has_no_volatility(self):
        """The reason for a covariance matrix: summing the two holdings'
        own volatilities would report a risky book here."""
        self.assertAlmostEqual(risk.portfolio_volatility_pct(frame(A=MARKET, B=-MARKET), {"A": 0.5, "B": 0.5}), 0.0)

    def test_unknown_when_a_large_holding_has_no_history(self):
        short = NOISE.where(NOISE.index >= DAYS - 20)
        self.assertIsNone(risk.portfolio_volatility_pct(frame(A=MARKET, B=short), {"A": 0.5, "B": 0.5}))
        self.assertIsNotNone(risk.portfolio_volatility_pct(frame(A=MARKET, B=short), {"A": 0.97, "B": 0.03}))


class TestBeta(unittest.TestCase):
    def test_known_betas(self):
        returns = frame(A=MARKET * 2, B=MARKET * 0.5)
        self.assertAlmostEqual(risk.portfolio_beta(returns, {"A": 0.3, "B": 0.4}, MARKET), 0.3 * 2 + 0.4 * 0.5)

    def test_unknown_without_enough_market_history(self):
        self.assertIsNone(risk.portfolio_beta(frame(A=MARKET), {"A": 1.0}, MARKET.iloc[:30]))
        self.assertIsNone(risk.portfolio_beta(frame(A=MARKET), {"A": 1.0}, MARKET * 0))


class TestConcentration(unittest.TestCase):
    def test_sectors_are_percent_of_nav(self):
        result = risk.sector_weights_pct({"A": 0.1, "B": 0.2, "C": 0.15}, {"A": "Energy", "B": "Tech", "C": "Energy"})
        self.assertAlmostEqual(result["Energy"], 25.0)
        self.assertAlmostEqual(result["Tech"], 20.0)

    def test_missing_sector_is_shown_not_dropped(self):
        self.assertEqual(list(risk.sector_weights_pct({"A": 0.1}, {"A": None})), ["Unknown"])


class TestFactorExposure(unittest.TestCase):
    def test_weighted_and_skips_missing_scores(self):
        scores = {"A": {"Value": 1.0, "Quality": None}, "B": {"Value": -1.0, "Quality": 2.0}}
        result = risk.factor_exposure({"A": 0.3, "B": 0.1, "C": 0.5}, scores)
        self.assertAlmostEqual(result["Value"], (0.3 - 0.1) / 0.4)
        self.assertAlmostEqual(result["Quality"], 2.0)

    def test_factor_nobody_has_is_absent(self):
        self.assertEqual(risk.factor_exposure({"A": 1.0}, {"A": {"Value": None}}), {})


class TestClusters(unittest.TestCase):
    def test_groups_what_moves_together(self):
        returns = frame(A=MARKET, B=MARKET + NOISE * 0.1, C=NOISE)
        clusters = risk.correlated_clusters(returns, {"A": 0.2, "B": 0.1, "C": 0.3}, 0.85)
        self.assertEqual([c["tickers"] for c in clusters], [["A", "B"]])
        self.assertAlmostEqual(clusters[0]["weight_pct"], 30.0)

    def test_opposite_moves_are_not_a_concentration(self):
        self.assertEqual(risk.correlated_clusters(frame(A=MARKET, B=-MARKET), {"A": 0.5, "B": 0.5}, 0.85), [])


if __name__ == "__main__":
    unittest.main()
