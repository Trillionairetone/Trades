# Restricted Tiingo price sample: pre-registration (frozen before any request)

Frozen: December 23, 2026, before any request to Tiingo. Status: **SET UP, NOT RUN.**
Authority: Anthony chose "Go ahead" on Dec 23, 2026 (05:12 UTC), which includes his confirmation that Tiingo's terms allow keeping the raw files. Fetching still waits for two things: the API key in the run environment, and his final go.

## Universe (mandatory 15 only)

The 15 issuer/ticker pairs come from the archived REAL Form 4 captures (run2 + run3) in v0.12.4, read from the issuer field. They match `PRICE_VALIDATION_SAMPLE_PLAN.md`:

- **run2:** AAPL (0000320193), MSFT (0000789019), JPM (0000019617)
- **run3:** APA, CLFD, GBCI, INVZ, KLXE, MAMA, NSPR, PW, TY, UPST, USCB, VTIX

There are no extra strata. Free Sharadar access is unverified, so under the plan only the mandatory 15 run, and no extras are selected.

## Window

- One window covers all 15: **2022-01-03 to 2026-12-22**.
- It is derived from the filing dates. The earliest captured filing is AAPL's Form 4/A from Aug 2022; the latest is a run3 Form 4 from Dec 2026. The window ends at the last full session before this freeze.
- None of the 15 is a known recycled-ticker case, so a single run is enough.

## Files and hashes

| File | SHA-256 |
|---|---|
| `collect_tiingo_prices.py` (byte-identical to v0.12.4 manifest) | `1d8a9fef0ff34f359c5ce20f0b2397e09a7f901ef020a6a0d4428ce35223d913` |
| `queue_2022-01-03_2026-12-22.json` | `800170c373d70dc6dcd90cb27d4c32271582eb6e0695a131bbc49d0fb0ff9e91` |

- **Queue order** (as the collector sorts it): AAPL, MSFT, JPM, APA, CLFD, GBCI, INVZ, KLXE, MAMA, NSPR, PW, TY, UPST, USCB, VTIX.
- **Offline dry run:** with a fake client, fake key and no network, the queue gives 15 requests in that order, about 28 minutes at 120-second spacing.

## Run (only after the final go)

```sh
python3 -I collect_tiingo_prices.py \
  --queue queue_2022-01-03_2026-12-22.json \
  --start-date 2022-01-03 --end-date 2026-12-22 \
  --out run1 --state-dir quota --fixtures-root .
```

- The key comes from `TIINGO_API_KEY` in the run environment. Its value is never shown, logged or saved.
- Output goes to `run1/` and the quota state to `quota/`. Both are outside any Git repository.
- If the run stops partway, it resumes with a new `--out` (`run2`, ...) and the same `--fixtures-root .` and `quota`. Verified 200s and 404s are not fetched again.

## What this run does NOT do

- No strategy code is imported.
- No returns, signals, backtests, broker access or trades.
- No extra tickers, and no changes to the window after any response is seen.
- The report covers data quality only, under the plan's checks 1–7, with `TESTED` / `NOT_TESTED_NO_CASES` / `NOT_TESTED_NO_SOURCE`.
