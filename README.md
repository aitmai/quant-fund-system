# quant-fund-system — aitmai

Phase 0 build scaffold for the systematic $1,000,000 fund design in
[`DESIGN.md`](./DESIGN.md). See [`SETUP.md`](./SETUP.md) to get the Phase 0
milestone (GitHub Actions → Supabase, one row written to `job_runs`) running
end to end.

> ⚠️ Personal quant research and engineering project. Nothing here is
> financial or investment advice. See DESIGN.md §8.6 for the required
> backtest → paper-trade → small-pilot validation path before any real
> capital is deployed.

## What's in this scaffold

| Path | Purpose |
|---|---|
| `migrations/001_initial_schema.sql` | Every table from DESIGN.md §6, run once against Supabase |
| `migrations/002_phase1_ingestion.sql` | Phase 1 additions: provider selection, per-ticker provider audit, daily usage ledger |
| `migrations/003_sec_edgar_fundamentals.sql` | `universe.cik` column (for EDGAR lookups) + updated fundamentals budget config for the EDGAR provider swap |
| `scripts/test_connection.py` | Phase 0 milestone script — proves DB connectivity |
| `scripts/run_universe_sync.py` | Phase 1: index constituent diffing (S&P 500 / Russell 1000) → `universe` |
| `scripts/upload_manual_tickers.py` | Phase 1: manual ticker list upload → `universe` |
| `scripts/run_ingestion_cron.py` | Phase 1: daily price + fundamentals backfill/maintenance |
| `scripts/run_factor_scoring_cron.py` | Daily sector-relative factor scoring → `factor_scores` |
| `src/providers/` | Price providers (Tiingo, yfinance) behind a shared interface + automatic fallback; SEC EDGAR fundamentals client |
| `src/universe/` | Index constituent sources + diffing/upload/liquidity-filter logic |
| `src/ingestion/` | Backfill-then-maintenance orchestration + daily/rolling-30-day budget tracking |
| `src/scoring/` | Phase 2: bulk data fetch, momentum/low-vol/quality/value raw factors, sector-relative z-scoring |
| `.github/workflows/hello_world.yml` | Runs the Phase 0 milestone on GitHub Actions |
| `.github/workflows/keepalive.yml` | Monthly commit preventing GitHub's 60-day scheduled-workflow disable (fix #1) |
| `.github/workflows/price_ingestion_cron.yml` | Daily price ingestion cron (scheduled — validated, provider fallback + request pacing in place) |
| `.github/workflows/fundamentals_ingestion_cron.yml` | Fundamentals ingestion cron (manual-trigger-only until the SEC EDGAR provider is validated live) |
| `.github/workflows/universe_sync.yml` | Monthly universe reconciliation cron |
| `.github/workflows/factor_scoring_cron.yml` | Daily factor scoring after the US close |
| `requirements.txt` | Pinned exact versions (fix #6 — reproducibility across a multi-week backtest) |
| `.env.example` | Every environment variable this system needs |
| `SETUP.md` | Step-by-step Phase 0 + Phase 1 instructions |
| `DESIGN.md` | The full design spec this scaffold implements |

## Price data providers

Both Tiingo and yfinance are built into the backend behind a shared
`PriceProvider` interface (`src/providers/`). `ingestion_config.active_provider`
in Postgres picks which is tried first; if it fails with a retryable error
(rate limit, timeout, empty/throttled response), ingestion automatically
falls back to the other one for that ticker and records which provider
actually served the data in `ingestion_state.last_provider_used`. A future
GUI toggle (Phase 8) only needs to write to `active_provider` — no other
code changes required.

Default: `yfinance` (no API key needed). Switch to Tiingo by setting
`TIINGO_API_KEY` and running:
```sql
UPDATE ingestion_config SET active_provider = 'tiingo' WHERE data_type = 'price';
```

## Fundamentals data provider

Fundamentals ingestion (`src/providers/sec_edgar_provider.py`) uses **SEC
EDGAR's free XBRL API** — no key, no plan tiers, ever. This replaced FMP
(2026-07-13) after FMP's free tier turned out to plan-gate `ratios`,
`key-metrics`, *and* `income-statement` for essentially every S&P 500
ticker, confirmed via live 402 responses.

The tradeoff: EDGAR hands you raw filed numbers (net income, total
liabilities, shares outstanding, etc.), not pre-computed ratios — ROE,
debt/equity, EV/EBITDA, and FCF yield are all computed from those raw
XBRL facts in code, with the same defensive multi-candidate-tag handling
used elsewhere in this codebase for exactly the reason XBRL tagging is
inconsistent company-to-company. Needs `universe.cik` (SEC's Central
Index Key), which is captured automatically during S&P 500 universe sync
from Wikipedia's constituents table — no separate lookup step required.

Set `SEC_EDGAR_USER_AGENT` in `.env` (a descriptive string identifying
who's making requests — SEC's fair-access policy, not optional; requests
without one commonly get a 403). No other configuration needed.

## Phase 2 — Factor Scoring

`src/scoring/` computes the four factors from DESIGN.md §3 Stage 2 —
momentum, low-volatility, quality, value — as raw z-scores written to
`factor_scores` (no fixed-weight composite; that's Stage 3's job).

Two design calls made 2026-07-13 that DESIGN.md itself doesn't specify:
- **Z-scoring is sector-relative**, not universe-wide (Quality within
  Tech compared to Tech, not to Utilities).
- **Missing data excludes a ticker from that factor** (NULL), never
  imputes a neutral/zero score — an imputed "average" would tell Stage
  3's model something false about a ticker we genuinely have no data on.

Every run prints a diagnostic: how many active tickers are missing each
factor, against the total active universe — not buried in a warning.

**Known gap, flagged not silently decided:** DESIGN.md specifies Quality
as "ROE, margin stability, debt/equity," but the `fundamentals` table
(built in Phase 1) has no margin-history column. `earnings_variance`
(trailing-4-quarter EPS stdev, already computed during ingestion) is
substituted as the stability component — a genuine proxy, not the same
metric. Also, `factor_scores.decile_rank` is left NULL: DESIGN.md's
fix #5 removed the fixed-weight composite this column was presumably
built around, and no per-factor decile meaning is specified anywhere.

## Daily ranking

Set `DATABASE_URL` in `.env` and apply the migrations below. Add tickers with
sector information and provide a CIK for SEC ingestion. For a full 36-month
training window allow extra history for the previous signal and 252-session
momentum warmup. Set `PRICE_BACKFILL_YEARS=5` before a fresh backfill and
allow more time for older backtests. New symbols may have shorter histories.

```sh
python scripts/run_ingestion_cron.py --manual
python scripts/run_factor_scoring_cron.py --manual
python scripts/run_ml_ranking_cron.py
```

[Pipeline](http://localhost:5000/pipeline) can also run the last two steps.
Each ranking recomputes and saves its own factor snapshot. Ranking, model
archiving and backtests share the same feature and rolling training code.
No weekly score backfill or precomputed labels are required. The optional
`scripts/train_ml_ranking_model.py` archives the fit for inspection.

The default date is the last closed XNYS session, including early closes.
An explicit score date must be a closed session. Price ingestion checks
the actual closing quote before marking a symbol complete. The pipeline
shows the label cutoff, factor counts and reasons for unranked symbols.
Momentum compares the closes 21 and 252 sessions ago. Low volatility uses
60 daily returns. Sector normalization needs at least two valid values.
A symbol with no eligible factors today receives no rank. Partial inputs
use training-set medians after monthly aggregation.

## Local daily backtests

Install the dependencies in `requirements.txt` and apply the numbered SQL
migrations through [010](migrations/010_research_audit.sql) to the project's
PostgreSQL database. Start `python app.py`, then open [Strategies](http://localhost:5000/strategies)
or [Backtest](http://localhost:5000/backtest). The form runs the simulation
on submission. No separate task worker or pre-trained model is required.

The strategy list provides **New strategy**, **Edit**, **Use in backtest**
and a link to the latest completed report. Saving returns to the list.
All strategies are editable. The initial strategy buys the highest-ranked stock from the previous US
trading session at the next open and exits at the close. Custom strategies
have one literal name and separate Chinese and English descriptions. Editing
a strategy leaves previous runs' settings and descriptions intact.

Select the previous session's ML rank or require the same stock at that
rank on both preceding sessions. Choose an allocation, a minimum probability
and an optional 20-session trend filter. Ties use ticker order.
Without the requested rank on the immediately preceding exchange session,
the simulator cannot open a position, including at the close. Planned
exits still execute. Daily rankings are recomputed for each run and do
not depend on the Pipeline page's saved factor or ML ranking dates.

Entry and exit independently use the session open or close. Day 0 is the
entry date and only supports buying at the open and selling at the close.
Day 1 is the next exchange session. Only one position can be open. An exit
at the open permits a new entry at that day's close. Other signals during
the holding period are ignored. A missing entry price skips the order.
A missing exit or valuation price stops the run. Unfinished positions are
marked at the final close and excluded from the win rate. The simulation
uses whole shares. Default assumptions are 0.11 bps in fees per side,
a zero minimum per order, 1 bp adverse slippage per side and an entry cap
of 1% of the preceding session's volume. The form offers zero, base and
stress cost scenarios and accepts custom inputs. These are simulation
assumptions. Orders use the prior close to set requested shares. Cash at
execution may further reduce the fill. Exits liquidate the full position.

Each run computes daily sector-relative factors from local prices and dated
filings. The four-factor version uses reports filed before the signal day
and excludes placeholder filing dates equal to period ends. Inference uses
month-to-date means. Before each month, logistic regression trains on
12 or more complete sample months within a trailing 36-month window.
Every training month's final 21-session forward return must already have
matured. The target is the top decile of monthly mean forward returns.
The target stays fixed even when a strategy uses a different holding period.

The simulator writes only to `backtest_*` tables. Click a signal date to
see that day's factors, ranking and final training outcome date. Existing
legacy queue records have no strategy and remain read-only. Each new run
uses today's active universe and sectors across the simulation, so results
are subject to survivorship bias and historical data revisions. This is
a local research tool for small universes. It does not reconstruct
historical membership, simulate an order book, or separately account for
dividends, splits and taxes.

## Tests and coverage

Use Python 3.12 and install `requirements.txt` and `coverage==7.18.1`.
For the database tests, set `RESEARCH_TEST_DSN` to a PostgreSQL test
database with permission to create temporary tables. Each test class
applies the migrations in its connection's temporary schema. Tests that
require PostgreSQL are skipped when this variable is absent.

```sh
python -m coverage run --branch --source=src,scripts -m unittest discover -s tests -v
python -m coverage report --precision=2
python -m coverage html
```

The [research workflow](.github/workflows/research-tests.yml) runs these
tests with an isolated PostgreSQL service. It checks combined line and
branch coverage of at least 80% overall, 90% for `src` and 95% for the backtest engine,
market loader, rolling model and daily factor and ranking jobs.

## Security notes (this repo is public)

- Every credential lives in GitHub Secrets — never in code, workflow YAML, or
  anything committed. Workflow run logs are public.
- No fetched market data is ever written into this repository. `.gitignore`
  blocks common data-cache paths defensively, but the real guarantee is
  architectural: no script here writes fetched data anywhere under this
  directory. All of it goes to Supabase.
- Strategy parameters (factor weights, thresholds, exit rules) are visible in
  this repo. That's a deliberate, accepted trade-off for zero-cost compute —
  see DESIGN.md §12.

## License

MIT © 2026 aitmai
