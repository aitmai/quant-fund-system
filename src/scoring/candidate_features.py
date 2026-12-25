"""
Candidate feature computations ported from scripts/feature_experiment.py.

Pure pandas/numpy — no database access here; the fetch helpers live in
monthly_features.py. Every formula, constant and min_periods window is
kept numerically identical to the offline experiment so the production
panel reproduces the ablation results exactly.

Price candidates are computed from daily OHLCV bars, fundamentals
candidates from raw XBRL facts (one row per report date), and `size`
from shares outstanding x raw close at the month-end snapshot. All 26
candidates are then sector-z-scored per month with the same
sector_zscore() convention the four base factors use.
"""

from typing import Iterable

import numpy as np
import pandas as pd

from src.scoring.zscore import sector_zscore

BENCHMARK = "SPY"
TRADING_DAYS_PER_YEAR = 252
AVG_QUARTER_DAYS = 365.25 / 4.0

PRICE_CANDIDATES = [
    "avg_dollar_volume",     # 2
    "amihud",                # 4
    "overnight_12m",         # 17
    "intraday_12m",          # 17
    "beta_252",              # 16
    "corr_252",              # 16
    "vol_scaled_momentum",   # 1
    "dist_52w_high",         # 15
    "max_drawdown_252",      # 5
    "trend_r2_252",          # 14
    "volume_trend",          # 13
    "gap_freq",              # 19
    "vol_ratio_20_120",      # 6
    "range_vol_20",          # 18
]

FUND_CANDIDATES = [
    "sue",                    # 7
    "operating_margin",       # 9
    "operating_margin_trend", # 9
    "fcf_margin",             # 11
    "interest_coverage",      # 10
    "asset_turnover",         # 12
    "cash_to_assets",         # 12
    "capex_intensity",        # 22
    "accruals",               # 21
    "earnings_growth",        # 8
    "share_count_change",     # 20
]

# size (#3) is built in the panel assembly from shares x close, not here
ALL_CANDIDATES = FUND_CANDIDATES + ["size"] + PRICE_CANDIDATES

FLOW_COLS = [
    "eps",
    "revenue",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "capex",
    "depreciation",
    "interest_expense",
    "income_tax",
]


def price_candidates(prices: pd.DataFrame, months: Iterable) -> pd.DataFrame:
    """Daily-OHLCV candidate features, snapshotted at each month-end date
    in `months` (the last trading date of each month).

    `prices` columns: ticker, date, open, high, low, close, volume,
    adj_close. Returns one row per (month, ticker) with the 14
    PRICE_CANDIDATES columns plus the raw `close` at the snapshot.
    """
    out_cols = ["month", "ticker"] + PRICE_CANDIDATES + ["close"]
    if prices.empty:
        return pd.DataFrame(columns=out_cols)

    p = prices.copy()
    p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
    # Same price definition as data_fetch.fetch_price_panel: adj_close first,
    # raw close only as a fallback.
    p["price"] = p["adj_close"].fillna(p["close"])
    # Adjustment factor used to bring raw open/high/low onto the same
    # split/dividend-adjusted basis as adj_close.
    p["adj_factor"] = (p["adj_close"] / p["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)

    mm = pd.DataFrame({"month": pd.to_datetime(pd.Series(list(months)))})
    month_index = mm["month"].values

    spy = p[p["ticker"] == BENCHMARK].sort_values("date")
    spy_ret = spy.set_index("date")["price"].pct_change()
    spy_ret.index = pd.to_datetime(spy_ret.index)

    rows = []
    for ticker, g in p[p["ticker"] != BENCHMARK].groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        price = g["price"].astype(float)
        close = g["close"].astype(float)
        volume = g["volume"].astype(float)
        factor = g["adj_factor"].astype(float)
        open_adj = g["open"].astype(float) * factor
        high_adj = g["high"].astype(float) * factor
        low_adj = g["low"].astype(float) * factor

        ret = price.pct_change()
        dollar_vol = (close * volume).replace(0, np.nan)
        logp = np.log(price.where(price > 0))
        t = pd.Series(np.arange(len(g), dtype=float))

        f = pd.DataFrame({"date": g["date"]})

        # 2. liquidity: average dollar volume (60 trading days) + Amihud (#4)
        f["avg_dollar_volume"] = np.log(dollar_vol.rolling(60, min_periods=20).mean())
        f["amihud"] = np.log(
            (ret.abs() / dollar_vol).rolling(60, min_periods=20).mean() * 1e9
        )

        # 17. overnight vs intraday return split, accumulated over 252 days
        overnight = open_adj / price.shift(1) - 1.0
        intraday = price / open_adj - 1.0
        f["overnight_12m"] = np.log1p(overnight).rolling(252, min_periods=200).sum()
        f["intraday_12m"] = np.log1p(intraday).rolling(252, min_periods=200).sum()

        # 16. beta and correlation to SPY, 252 days
        spy_series = g["date"].map(spy_ret)
        spy_var = spy_series.rolling(252, min_periods=150).var()
        f["beta_252"] = ret.rolling(252, min_periods=150).cov(spy_series) / spy_var
        f["corr_252"] = ret.rolling(252, min_periods=150).corr(spy_series)

        # 1. volatility-scaled momentum (12-1 return / trailing annualised vol)
        mom = price.shift(21) / price.shift(252) - 1.0
        ann_vol = ret.rolling(252, min_periods=200).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        f["vol_scaled_momentum"] = mom / ann_vol

        # 15. distance from 52-week high
        roll_max = price.rolling(252, min_periods=200).max()
        f["dist_52w_high"] = price / roll_max - 1.0

        # 5. worst peak-to-trough drawdown over the trailing year
        drawdown = price / roll_max - 1.0
        f["max_drawdown_252"] = drawdown.rolling(252, min_periods=200).min()

        # 14. trend consistency: R^2 of log price vs a straight line
        f["trend_r2_252"] = logp.rolling(252, min_periods=200).corr(t) ** 2

        # 13. volume trend: 20-day vs 120-day average volume
        f["volume_trend"] = np.log(
            volume.rolling(20, min_periods=10).mean()
            / volume.rolling(120, min_periods=60).mean()
        )

        # 19. gap frequency: share of days with an overnight gap > 5%
        gap = (open_adj / price.shift(1) - 1.0).abs() > 0.05
        f["gap_freq"] = gap.astype(float).rolling(252, min_periods=200).mean()

        # 6. multi-horizon vol ratio (20d / 120d)
        f["vol_ratio_20_120"] = (
            ret.rolling(20, min_periods=15).std() / ret.rolling(120, min_periods=60).std()
        )

        # 18. range-based volatility (Parkinson, 20d, annualised)
        log_hl = np.log(high_adj / low_adj)
        f["range_vol_20"] = np.sqrt(
            log_hl.pow(2).rolling(20, min_periods=10).mean() / (4.0 * np.log(2))
        ) * np.sqrt(TRADING_DAYS_PER_YEAR)

        # Raw close on each day, snapshotted below — needed for `size`.
        f["close"] = close

        m = pd.DataFrame({"month": month_index}).sort_values("month")
        j = pd.merge_asof(m, f.sort_values("date"), left_on="month", right_on="date", direction="backward")
        j["ticker"] = ticker
        rows.append(j.drop(columns=["date"]))

    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.concat(rows, ignore_index=True)[out_cols]


def one_ticker_fundamentals(sub: pd.DataFrame) -> pd.DataFrame:
    """Derive candidate features per report date for one ticker.

    Raw XBRL duration facts mix quarterly (~90d) and annual (~365d)
    values at the same end date (the provider keeps whichever came last
    in the companyfacts JSON). We detect annual entries heuristically —
    a value > 2.5x the mean of the other observations in the same
    calendar year — and divide by 4 so everything is a single-quarter
    flow. Everything is then snapped onto a quarter grid (slot = elapsed
    days / average quarter length) so shift(4) is exactly one year ago
    even when a quarter is missing.
    """
    if sub.empty:
        return pd.DataFrame()
    sub = sub.sort_values("report_date").reset_index(drop=True)
    sub = sub.assign(report_date=pd.to_datetime(sub["report_date"]).astype("datetime64[ns]"))

    rd = sub["report_date"]
    year = rd.dt.year

    q = np.round((rd - rd.iloc[0]).dt.days.to_numpy() / AVG_QUARTER_DAYS).astype(int)
    keep = ~pd.Series(q).duplicated(keep="last").to_numpy()
    q = q[keep]
    sub = sub.loc[keep].reset_index(drop=True)
    rd = sub["report_date"]
    year = rd.dt.year

    def quarterized(col: str) -> pd.Series:
        s = sub[col].astype(float)
        cnt = s.groupby(year).transform("count")
        tot = s.groupby(year).transform("sum")
        denom = (cnt - 1).astype(float).where(cnt >= 3)
        other_mean = (tot - s) / denom
        annual = (cnt >= 3) & (s > 2.5 * other_mean.abs())
        return s.where(~annual, s / 4.0)

    full_q = pd.RangeIndex(q.min(), q.max() + 1)

    def to_slot(vals: pd.Series) -> pd.Series:
        return pd.Series(np.asarray(vals, dtype=float), index=q).reindex(full_q)

    flow = {c: to_slot(quarterized(c)) for c in FLOW_COLS if c in sub.columns}
    inst = {c: to_slot(sub[c]) for c in ("equity", "liabilities", "cash", "shares") if c in sub.columns}

    def ttm(s: pd.Series) -> pd.Series:
        return s.rolling(4, min_periods=4).sum()

    eps_q = flow["eps"]
    d4 = eps_q.diff(4)
    hist_std = d4.shift(1).rolling(8, min_periods=4).std()
    sue = d4 / hist_std

    rev_ttm = ttm(flow["revenue"])
    op_ttm = ttm(flow["operating_income"])
    ni_ttm = ttm(flow["net_income"])
    ocf_ttm = ttm(flow["operating_cash_flow"])
    capex_ttm = ttm(flow["capex"])
    int_ttm = ttm(flow["interest_expense"])
    eps_ttm = ttm(eps_q)

    assets = inst["equity"] + inst["liabilities"]
    op_margin = op_ttm / rev_ttm

    feat = pd.DataFrame(
        {
            "sue": sue,
            "operating_margin": op_margin,
            "operating_margin_trend": op_margin - op_margin.shift(4),
            "fcf_margin": (ocf_ttm - capex_ttm) / rev_ttm,
            "interest_coverage": op_ttm / int_ttm.where(int_ttm > 0),
            "asset_turnover": rev_ttm / assets,
            "cash_to_assets": inst["cash"] / assets,
            "capex_intensity": capex_ttm / rev_ttm,
            "accruals": (ni_ttm - ocf_ttm) / assets,
            "earnings_growth": (eps_ttm / eps_ttm.shift(4) - 1.0).where(eps_ttm.shift(4) > 0),
            "share_count_change": inst["shares"] / inst["shares"].shift(4) - 1.0,
            "shares": inst["shares"],
            "report_date": pd.Series(rd.to_numpy(), index=q).reindex(full_q),
        }
    )
    feat = feat.replace([np.inf, -np.inf], np.nan).dropna(subset=["report_date"])
    feat["report_date"] = pd.to_datetime(feat["report_date"]).astype("datetime64[ns]")
    return feat.sort_values("report_date").reset_index(drop=True)


def fundamental_candidates(raw: pd.DataFrame, months: Iterable) -> pd.DataFrame:
    """Fundamentals candidate features, snapped to each month-end date in
    `months` from the latest report date at-or-before it."""
    out_cols = ["month", "ticker"] + FUND_CANDIDATES + ["shares"]
    if raw.empty:
        return pd.DataFrame(columns=out_cols)

    raw = raw.copy()
    raw["report_date"] = pd.to_datetime(raw["report_date"]).astype("datetime64[ns]")

    mdf = pd.DataFrame({"month": pd.to_datetime(pd.Series(list(months)))}).sort_values("month")
    rows = []
    for ticker, sub in raw.groupby("ticker", sort=False):
        feat = one_ticker_fundamentals(sub)
        if feat.empty:
            continue
        j = pd.merge_asof(
            mdf, feat, left_on="month", right_on="report_date", direction="backward"
        )
        j["ticker"] = ticker
        rows.append(j.drop(columns=["report_date"]))
    if not rows:
        return pd.DataFrame(columns=out_cols)
    return pd.concat(rows, ignore_index=True)[out_cols]


def add_size(panel: pd.DataFrame) -> pd.DataFrame:
    """size (#3): log market cap = price x shares outstanding (shares from
    the latest filed report at-or-before the month-end, raw close at
    month-end)."""
    panel = panel.copy()
    shares = panel["shares"].astype(float)
    panel["size"] = np.log((shares * panel["close"]).where((shares > 0) & (panel["close"] > 0)))
    return panel


def zscore_candidates(panel: pd.DataFrame, sector_map: dict) -> pd.DataFrame:
    """Sector-relative z-score every candidate, per month (same convention
    as the existing factors). Adds one `<candidate>_z` column per entry in
    ALL_CANDIDATES."""
    panel = panel.copy()
    for c in ALL_CANDIDATES:
        panel[c + "_z"] = np.nan
        for m, g in panel.groupby("month", sort=False):
            valid = g[["ticker", c]].dropna()
            if valid.empty:
                continue
            z = sector_zscore(
                dict(zip(valid["ticker"], valid[c].astype(float))), sector_map
            )
            panel.loc[g.index, c + "_z"] = g["ticker"].map(z)
    return panel
