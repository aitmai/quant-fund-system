# Factor report card

Which factors carry information on their own, for how long, and how sure can
we be?

Stage 3 blends the four factors into one ranking. If that ranking is weak, its
accuracy cannot say which factor is to blame. This report tests each factor
separately, before any model is involved.

## Results

S&P 500, monthly, March 2005 to December 2024, 208 to 463 stocks a month.
Data downloaded on 2026-12-28.

**IC** (information coefficient) is the rank correlation between a score and
what happened next: 0 is no skill, 1 is a perfect ranking. **t** measures how
sure we can be that it is not luck.

| Question | Signal | 1 month | 3 months | 6 months |
|---|---|---|---|---|
| **Does it predict calmer prices?** | 252-day volatility | IC 0.670, t 70.9, supported | IC 0.755, t 64.6, supported | IC 0.773, t 48.0, supported |
| | 60-day volatility | IC 0.649, t 66.6, supported | IC 0.727, t 62.9, supported | IC 0.738, t 47.5, supported |
| **Does it predict higher returns?** | 252-day volatility | IC -0.019, t -1.1, not supported | IC -0.037, t -1.4, not supported | IC -0.035, t -1.0, not supported |
| | `lowvol_z` | IC -0.011, t -1.0, not supported | IC -0.026, t -1.5, not supported | IC -0.026, t -1.1, not supported |
| | `momentum_z` | IC -0.002, t -0.2, not supported | IC -0.010, t -0.6, not supported | IC -0.010, t -0.5, not supported |
| **Does it predict better return for the risk?** | 252-day volatility | IC 0.041, t 2.8, weak | IC 0.046, t 2.1, weak | IC 0.057, t 2.0, not supported |
| | `lowvol_z` | IC 0.035, t 3.6, supported | IC 0.039, t 2.8, weak | IC 0.045, t 2.5, weak |
| | `momentum_z` | IC 0.010, t 1.1, not supported | IC -0.002, t -0.1, not supported | IC -0.002, t -0.1, not supported |

The script prints every combination, including the ones left out here.

### What this means

1. **Volatility scores do what they describe.** Calm stocks tend to stay calm,
   for at least six months.
2. **A one-year window beats 60 days for that job.** On the same stocks, its IC
   is higher by 0.020, 0.027 and 0.034 at 1, 3 and 6 months (t above 5 each
   time). The published CryptoAIMeta v0.1 score uses 252 days, and this
   supports that choice. This project's `lowvol_z` uses 60.
3. **A calm score is not a buy signal.** Low volatility did not predict higher
   returns. The estimates lean slightly negative, but not reliably.
4. **Low volatility shows a small edge per unit of risk.** It passes the bar
   only at one month, and only for the 60-day versions. For `lowvol_z` the IC
   was 0.040 in the first half of the sample and 0.031 in the second.
5. **Momentum showed nothing in this sample.** That is a result about today's
   surviving large companies, not proof that momentum never works.

### How much hindsight can distort this

Scoring today's members even before they joined the index is an easy mistake:
companies often join *because* they rose. `--ignore-join-dates` makes that
mistake on purpose.

| 252-day volatility against 3-month returns | IC | t | Best minus worst decile | Verdict |
|---|---|---|---|---|
| Counted only after joining (default) | -0.037 | -1.4 | -2.9% | not supported |
| Counted before joining (biased) | -0.060 | -2.4 | -5.3% | backwards |

The biased version would have led us to claim that calm stocks reliably lose.

## Method

At each month end, using only prices known that day:

1. **Score** every stock that is in the index and trading. `momentum_z` and
   `lowvol_z` come from the production functions in `src/scoring/`
   (DESIGN.md §8.1), so the report tests the code that ships.
2. **Wait** 21, 63 and 126 trading days, starting the day after.
3. **Correlate** the two rankings, giving one IC per month.
4. **Average** the months. Outcome windows overlap, so the t-statistic uses a
   Newey-West correction. Without it, the same evidence is counted repeatedly.

| Signal | Meaning |
|---|---|
| `momentum_z` | Production: 12-1 month return, compared within sector |
| `lowvol_z` | Production: 60-day volatility, compared within sector |
| `lowvol_60d` | The same 60 days, compared across the market |
| `lowvol_252d` | The website's published rule: 252 days, at least 200 daily changes, compared across the market |

`lowvol_60d` exists so the two windows can be compared fairly, without the
sector adjustment getting in the way.

### Verdicts

These rules were written before any result was seen.

| Verdict | Rule |
|---|---|
| supported | t of 3 or more, and positive in both halves of the sample |
| weak | t of 2 or more, but misses "supported" |
| not supported | anything between |
| backwards | t of -2 or less |

The bar is 3 rather than the usual 2 because 36 combinations are tested. At 2,
some would pass by luck.

### The holdout stays closed

DESIGN.md §8.7 reserves the most recent 1 to 2 years for a single final check.
Choosing factors from this report counts as tuning, so by default it stops two
years before today. A later `--end-date` prints a warning.

## Running it

```bash
python scripts/run_factor_report.py --end-date 2024-12-28    # the results above
python scripts/run_factor_report.py --end-date 2024-12-28 --ignore-join-dates
python scripts/run_factor_report.py --from-db                # all four stored factors
```

Public mode takes a few minutes, mostly downloading, and needs no key or
database. Nothing is written to disk or to the database. Yahoo revises prices
and the member list changes, so a later run can differ slightly.

`--from-db` needs scores older than the holdout. With the default three years
of price backfill there is little left, so either backfill further or pass a
later `--end-date` and accept that the holdout has been used.

## Limits

- **Survivorship bias remains.** Join dates fix one half of the problem.
  Companies that failed or left the index are still missing, because free data
  does not cover them. This affects returns most, and probably flatters
  volatile stocks, since the ones that collapsed are absent.
- **Quality and value are not tested here.** They need the filings in the
  database. `--from-db` supports them, and was checked on a real Postgres with
  synthetic data only, not on the project's own database.
- **Sectors are today's**, applied to the past.
- **Join dates come from Wikipedia**, which records only the latest entry.
- **"Return for the risk" does not subtract the cash rate**, which slightly
  favours calm stocks when rates are high.
- **No trading costs.** An IC is evidence of information, not of profit.
- **The website's $5 minimum price is not applied**, because adjusted prices do
  not show what a stock actually traded at.

## What to do next

1. Run `--from-db` on the real database to get verdicts for quality and value.
2. Test a 252-day `lowvol_z` in Stage 3. This change deliberately leaves the
   production factors alone.
3. Consider a risk-adjusted Stage 3 label. The current one marks the top 10% by
   raw return, which none of the price signals predicted here.
