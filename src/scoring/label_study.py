"""
Label study: does the Stage 3 label teach the model anything besides
"buy volatile stocks"? (DESIGN.md §3 Stage 3.) Research only: nothing in the
live pipeline imports this module, and it writes nothing to the database.

EXPLORATORY. A rough version was run before this file existed, on data up to
December 2026. It suggested that a volatility-adjusted label removes the
tilt to volatile stocks, and the extra return with it. The definitions below
were committed before this version was run, and no other label was tried in it.

THE TWO LABELS. Both mark the top 10% of stocks on each score date.
  current   21-trading-day forward return.
  adjusted  (21-trading-day forward return - that date's median forward
            return across stocks) / the stock's trailing 60-day daily
            volatility, known on the score date.

RULES FIXED IN ADVANCE
  - One score date per month: the last trading day. Production averages
    weekly scores, which lets a month's features overlap its own label.
  - Features are momentum_z and lowvol_z from the production functions.
    Quality and value need point-in-time filings and are left out.
  - The model is production's: median imputer, scaler, logistic regression,
    on the trailing 36 months. A month is trained on only if its 21-day
    window had closed by the test date.
  - Each test month buys an equal-weighted 10% of stocks by score. Four
    scores are compared on the same months: the model on each label, plain
    60-day volatility, and volatility relative to sector (the form the
    model sees).
  - Returns are measured against the average of all eligible stocks:
      raw         mean return of the picks, minus the average stock
      beta-adj    intercept from regressing that series on SPY's return
      vol-adj     mean of (return - median) / (volatility * sqrt(21)) over
                  the picks, minus the same for all stocks
  - Cost: 10 bps a side (top of DESIGN.md §8.2's 5-10 range), so each newly
    bought name is charged 20 bps for its round trip.
  - Standard errors are Newey-West with one lag.
  - HEADLINE: the adjusted label's beta-adjusted return after costs, with
    stocks counted only from the day they joined the index.
  - Data stops at 2024-12-31. DESIGN.md §8.7 reserves the latest 1-2 years.

LIMIT: companies that have left the index are still missing, so survivorship
bias remains even in the headline result.
"""
