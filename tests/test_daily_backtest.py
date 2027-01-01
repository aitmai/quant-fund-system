"""Deterministic backtest tests without the local database or network."""
import unittest
from datetime import date
from decimal import Decimal as D

import numpy as np
import pandas as pd

from src.backtest import InputError
from src.backtest.engine import Settings, simulate, strategy_fields
from src.scoring.point_in_time import daily_factors, rank_history, sessions
from src.backtest.service import _ranked_picks
from src.scoring.monthly_features import FEATURE_COLUMNS


class TestIntradaySimulation(unittest.TestCase):
    def setUp(self):
        self.dates = list(sessions(date(2026, 12, 24), date(2026, 12, 29)).date)
        self.form_fields = dict(name="Top 1", description_zh="日内交易", description_en="Buy and exit today")
        self.strategy = strategy_fields(self.form_fields)
        self.form = dict(start_date="2026-12-28", end_date="2026-12-29", strategy_id="test", capital=1000,
                         fee_bps=0, slippage_bps=0)
        self.settings = Settings.parse(self.form)
        a, b, c = self.dates
        self.picks = {a: ("AAA", .25, True), b: ("BBB", .3, False), c: ("CCC", .9, True)}
        self.volumes = {(day, ticker): 100000 for day in self.dates for ticker in ("AAA", "BBB", "CCC")}
        self.prices = {(a, "AAA"): (D(100), D(100)), (b, "AAA"): (D(100), D(110)), (b, "BBB"): (D(1), D(9)),
                       (c, "BBB"): (D(100), D(90))}

    def test_previous_session_over_holiday_compounding_and_cash_close(self):
        days, summary = simulate(self.dates, self.picks, self.prices, self.strategy, self.settings, volumes=self.volumes)
        self.assertEqual([d.day for d in self.dates], [24, 28, 29])
        self.assertEqual([d["ticker"] for d in days], ["AAA", "BBB"])
        self.assertEqual([d["qty"] for d in days], [10, 11])
        self.assertEqual(summary["ending_nav"], 990)
        self.assertEqual(summary["win_rate"], 50)
        self.assertEqual(summary["drawdown"], -10)

    def test_position_limit_costs_and_slippage_on_both_sides(self):
        self.strategy["allocation_pct"] = D(50)
        settings = Settings.parse(dict(self.form, fee_bps=10, slippage_bps=10))
        days, summary = simulate(self.dates[:2], self.picks, self.prices, self.strategy, settings, volumes=self.volumes)
        self.assertEqual(days[0]["qty"], 4)
        self.assertEqual(days[0]["buy"], D("100.1"))
        self.assertEqual(days[0]["sell"], D("109.89"))
        cost = D("0.21") * 4 + D("209.99") * 4 / 1000
        self.assertAlmostEqual(summary["total_cost"], float(cost))
        self.assertEqual(days[0]["nav"], 1040 - cost)

    def test_no_forward_fill_no_fallback(self):
        self.picks.pop(self.dates[1])
        days, result = simulate(self.dates, self.picks, {(self.dates[0], "AAA"): (D(100), D(100))}, self.strategy, self.settings, volumes=self.volumes)
        self.assertEqual([d["reason"] for d in days], ["No opening price", "No prior rank"])
        self.assertEqual(result["skipped"], 2)
        self.assertIsNone(result["win_rate"])
        self.assertEqual(result["total_return"], 0)

    def test_missing_yesterday_cannot_use_today_or_older_at_either_auction(self):
        a, b, c = self.dates
        picks = {a: self.picks[a], c: self.picks[c]}
        prices = {(day, ticker): (D(90), D(100)) for day in self.dates for ticker in ("AAA", "CCC")}
        for entry in ("open", "close"):
            strategy = dict(self.strategy, entry_time=entry,
                            exit_time="open" if entry == "close" else "close",
                            holding_days=int(entry == "close"))
            days, summary = simulate(self.dates, picks, prices, strategy, self.settings, volumes=self.volumes)
            self.assertEqual(summary["trades"], 1)
            self.assertEqual(days[-1]["signal_date"], b)
            self.assertEqual(days[-1]["reason"], "No prior rank")
            self.assertIsNone(days[-1]["held_ticker"])
            self.assertEqual([f[0] for f in days[-1]["fills"]], ["sell"] if entry == "close" else [])

    def test_missing_close_cannot_cancel_a_buy_retroactively(self):
        self.prices[self.dates[1], "AAA"] = (D(100), None)
        with self.assertRaisesRegex(InputError, "no closing price"):
            simulate(self.dates, self.picks, self.prices, self.strategy, self.settings, volumes=self.volumes)

    def test_held_stock_requires_daily_valuation_even_before_scheduled_exit(self):
        self.prices[self.dates[1], "AAA"] = (D(100), None)
        with self.assertRaisesRegex(InputError, "no closing price"):
            simulate(self.dates, self.picks, self.prices, dict(self.strategy, holding_days=2),
                     self.settings, volumes=self.volumes)

    def test_minimum_sale_fee_cannot_leave_negative_nav(self):
        self.prices[self.dates[1], "AAA"] = (D(100), D(1))
        settings = Settings.parse(dict(self.form, minimum_fee=400))
        with self.assertRaisesRegex(InputError, "Sale fees exhausted"):
            simulate(self.dates, self.picks, self.prices, self.strategy, settings, volumes=self.volumes)

    def test_probability_and_trend_filters(self):
        self.strategy.update(min_probability_pct=D(30), trend_filter=True)
        days, _ = simulate(self.dates, self.picks, self.prices, self.strategy, self.settings, volumes=self.volumes)
        self.assertEqual([d["reason"] for d in days], ["Below threshold", "Trend filter"])

    def test_volume_and_cash_cap_at_auction_and_asymmetric_costs(self):
        a, b, _ = self.dates
        self.prices[b, "AAA"] = (D(80), D(90))
        settings = Settings.parse(dict(self.form, fee_bps=0, sell_fee_bps=100, minimum_fee=1))
        for volume, expected in [(700, 7), (100000, 9)]:
            days, m = simulate([a, b], self.picks, self.prices, self.strategy, settings,
                               volumes={(a, "AAA"): volume, (b, "AAA"): 1})
            self.assertEqual(days[0]["qty"], expected)
            self.assertEqual(days[0]["fills"][0][2].requested, 9)
            self.assertEqual(m["reduced_orders"], int(expected == 7))
            self.assertAlmostEqual(m["total_fees"], 1 + expected * .9)
            self.assertEqual(m["total_slippage"], 0)
            self.assertAlmostEqual(m["ending_nav"], 1000 + expected * 10 - m["total_fees"])
        self.prices[b, "AAA"] = (D(220), D(220))
        day, m = simulate([a, b], self.picks, self.prices, self.strategy, settings, volumes=self.volumes)
        self.assertEqual(day[0]["qty"], 4)
        self.assertEqual(m["reduced_orders"], 1)

    def test_missing_liquidity_and_order_rejections(self):
        a, b, _ = self.dates
        for vol, px, reason in [(None, 101, "Missing prior price or volume"), (10, 101, "Volume limit"),
                                (10000, 1001, "Insufficient cash"), (10000, None, "No opening price")]:
            self.prices[b, "AAA"] = (D(px) if px else None, D(90))
            days, m = simulate([a, b], self.picks, self.prices, self.strategy, self.settings,
                               volumes={(a, "AAA"): vol})
            self.assertEqual(days[0]["reason"], reason)
            self.assertEqual(m["total_cost"], 0)
        with self.assertRaisesRegex(InputError, "precede"):
            simulate([b, b], {}, {}, self.strategy, self.settings, volumes={})
        with self.assertRaisesRegex(InputError, "No trading sessions"):
            simulate([a], {}, {}, self.strategy, self.settings, volumes={})

    def test_cost_defaults_and_input_bounds(self):
        settings = Settings.parse(dict(start_date="2024-07-01", end_date="2024-07-02", strategy_id="a"))
        self.assertEqual((settings.fee_bps, settings.sell_fee_bps, settings.slippage_bps,
                          settings.minimum_fee, settings.volume_pct), (D("0.11"), D("0.11"), 1, 0, 1))
        for name in ("X" * 81, "a\x00b"):
            with self.assertRaisesRegex(InputError, "run name"):
                Settings.parse(dict(self.form, run_name=name))
        for key in ("sell_fee_bps", "minimum_fee", "volume_pct", "fee_bps", "slippage_bps"):
            for value in ("-1", "NaN", "Infinity", 1000001):
                with self.subTest(key=key), self.assertRaises(InputError):
                    Settings.parse(dict(self.form, **{key: value}))

    def test_validation(self):
        for config in [dict(name=" "), dict(description_zh=""), dict(description_en=" "),
                       dict(holding_days="1.5"), dict(holding_days=-1), dict(signal_rule="today"),
                       dict(entry_time="close"), dict(exit_time="open"), dict(entry_time="vwap"),
                       dict(pick_rank="1.1"), dict(min_probability_pct="NaN"), dict(allocation_pct=101)]:
            with self.subTest(config=config), self.assertRaises(InputError):
                strategy_fields({**self.form_fields, **config})
        for extra in [dict(start_date="2027-01-01"), dict(capital="Infinity"), dict(fee_bps=-3),
                      dict(slippage_bps="bad"), dict(strategy_id=""), dict(factors="unexpected")]:
            with self.subTest(extra=extra), self.assertRaises(InputError):
                Settings.parse(dict(self.form, **extra))

    def test_all_auction_pairs_with_one_overnight(self):
        _, b, c = self.dates
        self.prices[c, "AAA"] = (D(115), D(120))
        # The next session's candidate must not alter which position is sold.
        for entry, price in [("open", 100), ("close", 110)]:
            for exit_time, sale in [("open", 115), ("close", 120)]:
                with self.subTest(entry=entry, exit=exit_time):
                    strategy = dict(self.strategy, holding_days=1, entry_time=entry, exit_time=exit_time)
                    days, summary = simulate(self.dates, self.picks, self.prices, strategy, self.settings, volumes=self.volumes)
                    self.assertEqual(days[0]["nav"], 1000 + (110 - price) * (1000 // price))
                    self.assertEqual(days[0]["held_ticker"], "AAA")
                    self.assertEqual(days[1]["fills"][0][2].entry_date, b)
                    self.assertEqual(days[1]["fills"][0][2].signal_date, self.dates[0])
                    self.assertEqual(days[1]["sell"], sale)
                    self.assertEqual(summary["trades"], 1)
                    self.assertEqual(summary["win_rate"], 100)
                    if (entry, exit_time) == ("close", "open"):
                        self.assertEqual([f[0] for f in days[1]["fills"]], ["sell", "buy"])
                        self.assertEqual(days[1]["held_ticker"], "BBB")
                    else:
                        self.assertEqual(len(days[1]["fills"]), 1)
                        self.assertIsNone(days[1]["held_ticker"])

    def test_hold_through_holiday_and_mark_unfinished_trade(self):
        dates = list(sessions(date(2026, 12, 23), date(2026, 12, 29)).date)
        prices = {(day, "AAA"): (D(100), D(value)) for day, value in zip(dates[1:], [90, 110, 99])}
        prices[dates[0], "AAA"] = (D(100), D(100))
        self.volumes[dates[0], "AAA"] = 100000
        picks = {day: ("AAA", .5, True) for day in dates}
        strategy = dict(self.strategy, holding_days=2)
        short, summary = simulate(dates[:-1], picks, prices, strategy, self.settings, volumes=self.volumes)
        self.assertEqual(summary["open_ticker"], "AAA")
        self.assertEqual(summary["open_value"], 1100)
        self.assertIsNone(summary["win_rate"])
        self.assertEqual(summary["trades"], 0)
        full, summary = simulate(dates, picks, prices, strategy, self.settings, volumes=self.volumes)
        self.assertEqual(full[:-1], short)
        self.assertEqual([d["day"].day for d in full], [24,28,29])
        self.assertEqual([len(d["fills"]) for d in full], [1,0,1])
        self.assertEqual(summary["ending_nav"], 990)
        self.assertEqual(summary["win_rate"], 0)

    def test_signal_confirmation_requires_exact_prior_session(self):
        strategy = dict(self.strategy, signal_rule="confirmed_ml")
        earlier = date(2026, 12, 23)
        self.picks[earlier] = self.picks[self.dates[0]]
        daily, summary = simulate(self.dates, self.picks, self.prices, strategy, self.settings, volumes=self.volumes,
                                  previous_session=earlier)
        self.assertEqual(summary["trades"], 1)
        self.assertEqual(daily[1]["reason"], "Rank not confirmed")
        self.picks.pop(earlier)
        _, summary = simulate(self.dates, self.picks, self.prices, strategy, self.settings, volumes=self.volumes,
                              previous_session=earlier)
        self.assertEqual(summary["trades"], 0)

    def test_fees_and_slippage_across_days_and_missing_exit(self):
        strategy = dict(self.strategy, holding_days=1, exit_time="open")
        s = Settings.parse(dict(self.form, fee_bps=10, slippage_bps=10))
        with self.assertRaisesRegex(InputError, "no opening price"):
            simulate(self.dates, self.picks, self.prices, strategy, s, volumes=self.volumes)
        self.prices[self.dates[2], "AAA"] = (D(100), D(150))
        daily, summary = simulate(self.dates, self.picks, self.prices, strategy, s, volumes=self.volumes)
        self.assertEqual(summary["win_rate"], 0)
        self.assertEqual(daily[-1]["nav"], D("996.4"))
        self.assertAlmostEqual(summary["total_cost"], 3.6)


class TestPointInTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar = sessions(date(2023, 1, 3), date(2026, 6, 30))
        gen = np.random.default_rng(42)
        frames = []
        for sym in ["AAA", "BBB", "CCC", "DDD"]:
            px = 100 * np.exp(np.cumsum(gen.normal(0, 0.01, len(cls.calendar))))
            frames.append(pd.DataFrame(dict(ticker=sym, sector="tech", day=cls.calendar,
                                            adjusted=px, open=px, close=px)))
        cls.bars = pd.concat(frames, ignore_index=True)
        cls.cut = pd.Timestamp("2026-05-12")

    def test_trailing_windows_and_filing_availability(self):
        day = self.cut
        reports = pd.DataFrame(dict(
            ticker=["AAA","BBB","CCC"], period=pd.to_datetime(["2026-03-31","2026-03-31","2026-05-12"]),
            filed=[day, day, day], roe=[1, 2, 3], debt_equity=np.nan, earnings_variance=np.nan,
            ev_ebitda=np.nan, fcf_yield=np.nan,
        ))
        z, panel = daily_factors(self.bars, reports, self.calendar)
        self.assertTrue(z.loc[z.day == day, "quality_z"].isna().all())
        after = z[z.day == day + pd.Timedelta(days=1)]
        self.assertEqual(after.quality_z.count(), 2)
        px = panel.loc[:day]
        expected = px.iloc[-22] / px.iloc[-253] - 1
        vol = -px.pct_change().iloc[-60:].std()
        for name, raw in [("momentum_z", expected), ("lowvol_z", vol)]:
            actual = z[z.day == day].set_index("ticker")[name]
            np.testing.assert_allclose(actual, (raw - raw.mean()) / raw.std())

    def test_warmup_and_identical_monthly_returns_cannot_produce_probabilities(self):
        bars = self.bars.copy()
        # Three months suffice for a volatility estimate, not a trained model.
        for cal in [self.calendar[:75], self.calendar]:
            subset = bars[bars.day <= cal[-1]].copy()
            if len(cal) > 75:
                # Identical prices across all peers give only one target class.
                subset["adjusted"] = subset.day.map(bars[bars.ticker == "AAA"].set_index("day").adjusted)
            scored = rank_history(subset, pd.DataFrame(), cal, cal[0])
            self.assertTrue(scored.lowvol_z.notna().any())
            self.assertFalse(scored.probability.notna().any())
            self.assertFalse(scored.pick_rank.notna().any())

    def test_real_ranking_gap_does_not_reuse_earlier_or_current_scores(self):
        calendar = self.calendar[self.calendar <= self.cut]
        # Keep Friday and Tuesday scores, remove all Monday bars.
        friday, monday, tuesday = calendar[-3:]
        bars = self.bars[(self.bars.day <= tuesday) & (self.bars.day != monday)]
        signals = rank_history(bars, pd.DataFrame(), calendar, friday, price_only=True)
        picks = _ranked_picks(signals, 1)
        self.assertEqual(set(picks), {friday.date(), tuesday.date()})
        strategy = strategy_fields(dict(name="Test", description_zh="测试", description_en="Test"))
        settings = Settings.parse(dict(start_date=str(monday.date()), end_date=str(tuesday.date()),
                                       strategy_id="test", factors="price"))
        prices = {(r.day.date(), r.ticker): (D(str(r.open)), D(str(r.close))) for r in signals.itertuples()}
        days, result = simulate(list(calendar[-3:].date), picks, prices, strategy, settings,
                                volumes={k: 1000000 for k in prices})
        self.assertEqual([d["reason"] for d in days], ["No opening price", "No prior rank"])
        self.assertEqual(result["trades"], 0)

    def test_missing_or_late_training_cutoff_stops_the_run(self):
        signals = pd.DataFrame([dict(day=self.cut, ticker="AAA", pick_rank=1, probability=.5,
                                     label_end=pd.Timestamp("2026-04-30"), above_ma20=True)])
        self.assertEqual(_ranked_picks(signals, 1)[self.cut.date()][0], "AAA")
        for invalid in (pd.NaT, pd.Timestamp("2026-05-01"), self.cut, self.cut + pd.Timedelta(days=1)):
            signals.loc[0, "label_end"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(InputError, "training cutoff"):
                _ranked_picks(signals, 1)

    def test_unseen_prices_and_filings_cannot_change_earlier_scores(self):
        start = pd.Timestamp("2026-03-02")
        short = self.calendar[self.calendar <= self.cut]
        before = rank_history(self.bars[self.bars.day <= self.cut], pd.DataFrame(), short, start)
        changed = self.bars.copy()
        changed.loc[(changed.day > self.cut) & (changed.ticker == "AAA"), ["adjusted", "open", "close"]] *= 1.7
        future = pd.DataFrame(dict(ticker=["AAA","BBB"], filed=[self.cut, self.cut],
                                 period=pd.to_datetime(["2026-03-31"]*2), roe=[100, -1],
                                 debt_equity=np.nan, earnings_variance=np.nan,
                                 ev_ebitda=np.nan, fcf_yield=np.nan))
        after = rank_history(changed, future, self.calendar, start)
        cols = ["ticker","day", *FEATURE_COLUMNS, "probability","pick_rank","label_end"]
        self.assertGreater(before.probability.count(), 100)
        self.assertTrue((before.label_end < before.day.dt.to_period("M").dt.start_time).all())
        pd.testing.assert_frame_equal(before[cols], after.loc[after.day <= self.cut, cols])
