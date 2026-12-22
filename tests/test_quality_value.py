import unittest
from datetime import date

import pandas as pd

from src.scoring.quality_value import compute_quality_value_raw
from src.scoring.zscore import sector_zscore


def _fundamentals_row(ticker, roe=None, debt_equity=None, earnings_variance=None, fcf_yield=None, ev_ebitda=None):
    return {
        "ticker": ticker,
        "report_date": date(2025, 12, 31),
        "filed_date": date(2026, 2, 1),
        "roe": roe,
        "ev_ebitda": ev_ebitda,
        "fcf_yield": fcf_yield,
        "debt_equity": debt_equity,
        "earnings_variance": earnings_variance,
    }


class TestQualityValueRaw(unittest.TestCase):
    def test_all_metrics_present(self):
        df = pd.DataFrame([_fundamentals_row("AAA", roe=0.2, debt_equity=0.5, earnings_variance=0.1, fcf_yield=0.05, ev_ebitda=12.0)])
        quality, value = compute_quality_value_raw(df)

        self.assertEqual(quality["roe"]["AAA"], 0.2)
        self.assertEqual(value["fcf_yield"]["AAA"], 0.05)

    def test_debt_equity_sign_is_inverted(self):
        # Higher debt/equity is WORSE, so the raw sub-metric should be negative.
        df = pd.DataFrame([_fundamentals_row("AAA", debt_equity=0.5)])
        quality, _ = compute_quality_value_raw(df)
        self.assertEqual(quality["debt_equity_inv"]["AAA"], -0.5)

    def test_earnings_variance_sign_is_inverted(self):
        df = pd.DataFrame([_fundamentals_row("AAA", earnings_variance=0.3)])
        quality, _ = compute_quality_value_raw(df)
        self.assertEqual(quality["earnings_stability"]["AAA"], -0.3)

    def test_ev_ebitda_becomes_ebitda_ev_yield(self):
        # Lower EV/EBITDA (cheaper) is BETTER, so the raw sub-metric is the
        # yield EBITDA/EV, where higher = cheaper.
        df = pd.DataFrame([_fundamentals_row("AAA", ev_ebitda=15.0)])
        _, value = compute_quality_value_raw(df)
        self.assertAlmostEqual(value["ebitda_ev_yield"]["AAA"], 1 / 15.0)

    def test_negative_ebitda_ranks_below_every_positive_ebitda(self):
        # Regression: EV/EBITDA of -5 (EBITDA < 0, a loss-maker) used to be
        # negated to +5, beating a genuinely cheap 6x company on value.
        df = pd.DataFrame([
            _fundamentals_row("CHEAP", ev_ebitda=6.0),
            _fundamentals_row("PRICEY", ev_ebitda=40.0),
            _fundamentals_row("LOSS", ev_ebitda=-5.0),
        ])
        _, value = compute_quality_value_raw(df)
        y = value["ebitda_ev_yield"]
        self.assertGreater(y["CHEAP"], y["PRICEY"])
        self.assertGreater(y["PRICEY"], y["LOSS"])
        self.assertLess(y["LOSS"], 0)

    def test_zero_ev_ebitda_is_treated_as_missing(self):
        df = pd.DataFrame([_fundamentals_row("AAA", ev_ebitda=0.0)])
        _, value = compute_quality_value_raw(df)
        self.assertNotIn("AAA", value["ebitda_ev_yield"])

    def test_negative_equity_drops_debt_equity_and_roe(self):
        # Regression: D/E of -3 (negative book equity) used to be negated to
        # +3, scoring as the LEAST levered company. A loss over negative
        # equity also produced a positive ROE. Both are now missing.
        df = pd.DataFrame([_fundamentals_row("AAA", roe=0.4, debt_equity=-3.0, earnings_variance=0.2)])
        quality, _ = compute_quality_value_raw(df)
        self.assertNotIn("AAA", quality["debt_equity_inv"])
        self.assertNotIn("AAA", quality["roe"])
        # Earnings stability doesn't depend on equity, so it's kept.
        self.assertEqual(quality["earnings_stability"]["AAA"], -0.2)

    def test_zero_debt_equity_is_kept(self):
        # Zero debt with positive equity is the best leverage case, not a
        # negative-equity case.
        df = pd.DataFrame([_fundamentals_row("AAA", roe=0.1, debt_equity=0.0)])
        quality, _ = compute_quality_value_raw(df)
        self.assertEqual(quality["debt_equity_inv"]["AAA"], 0.0)
        self.assertEqual(quality["roe"]["AAA"], 0.1)

    def test_missing_submetric_is_absent_not_none(self):
        # A missing value should mean the ticker key doesn't exist in that
        # sub-dict at all — not present with a None/NaN value — so callers
        # can distinguish "missing" from "zero" with a plain `in` check.
        df = pd.DataFrame([_fundamentals_row("AAA", roe=0.2, debt_equity=None)])
        quality, _ = compute_quality_value_raw(df)
        self.assertIn("AAA", quality["roe"])
        self.assertNotIn("AAA", quality["debt_equity_inv"])

    def test_empty_panel_returns_empty_dicts(self):
        quality, value = compute_quality_value_raw(pd.DataFrame())
        self.assertEqual(quality["roe"], {})
        self.assertEqual(value["fcf_yield"], {})

    def test_multiple_tickers_independent(self):
        df = pd.DataFrame([
            _fundamentals_row("AAA", roe=0.2),
            _fundamentals_row("BBB", roe=0.1, debt_equity=1.0),
        ])
        quality, _ = compute_quality_value_raw(df)
        self.assertEqual(set(quality["roe"].keys()), {"AAA", "BBB"})
        self.assertEqual(set(quality["debt_equity_inv"].keys()), {"BBB"})



class TestSectorRankingWithNegativeDenominators(unittest.TestCase):
    """End to end through sector_zscore: the loss-maker must end up with
    the lowest value z-score in its sector, not the highest."""

    def test_loss_maker_has_lowest_value_z_in_sector(self):
        df = pd.DataFrame([
            _fundamentals_row("A", ev_ebitda=8.0),
            _fundamentals_row("B", ev_ebitda=12.0),
            _fundamentals_row("C", ev_ebitda=20.0),
            _fundamentals_row("LOSS", ev_ebitda=-4.0),
        ])
        _, value = compute_quality_value_raw(df)
        sectors = {t: "Tech" for t in ("A", "B", "C", "LOSS")}
        z = sector_zscore(value["ebitda_ev_yield"], sectors)
        self.assertEqual(min(z, key=z.get), "LOSS")
        self.assertEqual(max(z, key=z.get), "A")


if __name__ == "__main__":
    unittest.main()
