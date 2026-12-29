import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_label_basis import parse_constituents
from src.scoring import label_study as study


def random_prices(days=1500, stocks=40, seed=0):
    """Random walks where nothing is predictable and volatility differs by stock."""
    rng = np.random.default_rng(seed)
    daily = np.linspace(0.005, 0.03, stocks)
    returns = rng.normal(0, daily, size=(days, stocks))
    tickers = [f"S{i:02d}" for i in range(stocks)]
    prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)),
                          index=pd.bdate_range("2015-01-01", periods=days), columns=tickers)
    return prices, {t: f"Sector{i % 2}" for i, t in enumerate(tickers)}


def synthetic_panel(signal, months=100, stocks=200, seed=1):
    """A ready-made panel. Outcomes are noise plus `signal` x momentum, in
    units of each stock's own volatility."""
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.date_range("2010-01-31", periods=months, freq="ME"), stocks)
    n = months * stocks
    panel = pd.DataFrame({
        "date": dates, "row": np.repeat(np.arange(months) * 21, stocks),
        "ticker": np.tile([f"S{i}" for i in range(stocks)], months),
        "momentum_z": rng.normal(size=n), "volatility": rng.uniform(0.005, 0.03, n),
    })
    panel["lowvol_z"] = -(panel["volatility"] - 0.0175) / 0.0072
    panel["adjusted_return"] = np.sqrt(21) * (signal * panel["momentum_z"] + rng.normal(size=n))
    panel["forward_return"] = panel["adjusted_return"] * panel["volatility"]
    for label, outcome in (("current", "forward_return"), ("adjusted", "adjusted_return")):
        panel[f"label_{label}"] = panel.groupby("date")[outcome].transform(study.top_decile).astype(int)
    return panel


def t_stat(panel, score="adjusted"):
    mean, error = study.mean_and_error(study.monthly_results(study.walk_forward_scores(panel), score)["vol_adj"])
    return mean / error


class TestLabelDefinition(unittest.TestCase):
    def test_adjusted_return_matches_the_written_definition(self):
        prices, sectors = random_prices(days=400)
        panel = study.build_panel(prices, sectors)
        case = panel.dropna(subset=["forward_return"]).iloc[7]
        row = int(case["row"])
        forward = prices.iloc[row + 21] / prices.iloc[row] - 1
        daily = prices[case["ticker"]].iloc[row - 60: row + 1].pct_change().dropna()
        self.assertEqual(len(daily), 60)
        expected = (forward[case["ticker"]] - forward.median()) / daily.std(ddof=1)
        self.assertAlmostEqual(case["adjusted_return"], expected)

    def test_only_the_current_label_favours_volatile_stocks(self):
        rates = study.winner_rate_by_volatility(synthetic_panel(signal=0))
        self.assertGreater(rates.loc[5, "label_current"], 3 * rates.loc[1, "label_current"])
        self.assertLess((rates["label_adjusted"] - 0.10).abs().max(), 0.02)

    def test_a_stock_counts_only_from_the_day_it_joined(self):
        prices, sectors = random_prices(days=400)
        joined = {t: pd.Timestamp("2000-01-01") for t in prices}
        joined["S00"] = pd.Timestamp("2016-05-15")
        joined["S01"] = pd.NaT
        panel = study.build_panel(prices, sectors, joined)
        self.assertEqual(panel.loc[panel["ticker"] == "S00", "date"].min(), pd.Timestamp("2016-05-31"))
        self.assertNotIn("S01", set(panel["ticker"]))


class TestNoLeakage(unittest.TestCase):
    def test_changing_later_prices_does_not_change_a_score(self):
        prices, sectors = random_prices()
        before = study.walk_forward_scores(study.build_panel(prices, sectors))
        day = sorted(before["date"].unique())[5]
        changed = prices.copy()
        later = changed.index > day
        changed.loc[later] *= np.random.default_rng(9).uniform(0.2, 5, size=(later.sum(), changed.shape[1]))
        after = study.walk_forward_scores(study.build_panel(changed, sectors))
        columns = ["ticker", *study.SCORES]
        pd.testing.assert_frame_equal(before.loc[before["date"] == day, columns].reset_index(drop=True),
                                      after.loc[after["date"] == day, columns].reset_index(drop=True))

    def test_a_month_is_not_trained_on_until_its_window_closes(self):
        panel = synthetic_panel(signal=0, months=40)
        first = study.walk_forward_scores(panel)["date"].min()
        self.assertEqual(first, sorted(panel["date"].unique())[36])
        panel["row"] = panel["row"] // 21 * 20  # score dates 20 days apart: the latest window is still open
        first = study.walk_forward_scores(panel)["date"].min()
        self.assertEqual(first, sorted(panel["date"].unique())[37])


class TestSignalDetection(unittest.TestCase):
    def test_planted_signal_is_found(self):
        self.assertGreater(t_stat(synthetic_panel(signal=0.10)), 4)

    def test_random_noise_shows_no_signal(self):
        t_stats = [t_stat(synthetic_panel(signal=0, seed=seed)) for seed in range(10)]
        self.assertLess(abs(np.mean(t_stats)), 1)
        self.assertLessEqual(sum(abs(t) > 2 for t in t_stats), 2)


class TestAccounting(unittest.TestCase):
    def test_costs_turnover_and_overlap(self):
        month = pd.DataFrame({"ticker": [f"S{i}" for i in range(20)], "volatility": np.linspace(0.01, 0.03, 20),
                              "forward_return": 0.0, "adjusted_return": 0.0})
        month["sector_volatility"] = month["volatility"]
        months = []
        for date, best in (("2020-01-31", [18, 19]), ("2020-02-29", [18, 0])):
            months.append(month.assign(date=pd.Timestamp(date), current=month.index.isin(best).astype(float)
                                       + month.index / 1000))
        result = study.monthly_results(pd.concat(months, ignore_index=True), "current")
        # rank(pct) >= 0.9 keeps 3 of 20: the two best and stock 17 or 19.
        self.assertAlmostEqual(result["turnover"].iloc[0], 1)
        self.assertAlmostEqual(result["turnover"].iloc[1], 1 / 3)
        self.assertAlmostEqual(result["cost"].iloc[1], 0.0020 / 3)
        self.assertAlmostEqual(result["overlap_volatility"].iloc[0], 1)
        self.assertAlmostEqual(result["overlap_volatility"].iloc[1], 2 / 3)

    def test_beta_adjustment_removes_market_exposure(self):
        rng = np.random.default_rng(3)
        market = rng.normal(0.01, 0.04, 120)
        series = 0.002 + 0.5 * market + rng.normal(0, 0.001, 120)
        mean, error = study.mean_and_error(series, market)
        self.assertAlmostEqual(mean, 0.002, delta=0.0005)
        self.assertLess(error, 0.0003)

    def test_constituents_parser_reads_join_dates(self):
        html = ("<table id='constituents'><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th></tr>"
                "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td><td>2010-02-16</td></tr></table>")
        row = parse_constituents(html).iloc[0]
        self.assertEqual((row["ticker"], row["sector"], row["joined"]), ("BRK-B", "Financials", pd.Timestamp("2010-02-16")))


if __name__ == "__main__":
    unittest.main()
