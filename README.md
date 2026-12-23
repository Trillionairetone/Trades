# wsi-price-sample (run-once)

Pre-registered, one-time Tiingo price sample for Wall Street Intelligence. See PREREGISTRATION.md.

- Runs `run_once.py` once (restart policy NEVER). It checks pinned hashes, checks the private bucket, runs the frozen collector, uploads raw files, quota state, log and manifest to the bucket, then exits.
- Needs `TIINGO_API_KEY` (set by the owner in Railway, never committed) and the `WSI_*` bucket settings.
- No strategy code, returns, signals, backtests or trading. Unrelated to `main`.
