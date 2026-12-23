#!/usr/bin/env python3
"""UNVERIFIED Tiingo daily fixture collector. Write-only deliverable for v0.12.3.

Do not run until collection is separately approved. Only raw fixture collection;
no strategy imports, signals or backtest. Use one state directory on one host
for all requests on the same account. It cannot enforce quotas for other tools
or hosts using that account. Default spacing is 120 seconds; minimum spacing is 72 seconds. Quotas are
50/hour, 1,000/day and 500 unique symbols per UTC month. Keep the explicit
state directory with the fixtures and reuse it for every run.
HTTPS_PROXY or https_proxy selects the same pinned CONNECT destination;
empty values mean unset; differing non-empty variables are refused. For intercepting proxies, SSL_CERT_FILE
must point to the appropriate trusted CA bundle. Never disable TLS verification.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import stat
from urllib.parse import urlsplit
import tempfile
import time

KEY_ENV = "TIINGO_API_KEY"
HOST = "api.tiingo.com"
MONTHLY_SYMBOL_BUDGET = 500
TICKER = re.compile(r"[A-Z0-9][A-Z0-9.-]{0,31}", re.ASCII)
KEY = re.compile(r"[A-Za-z0-9._~-]{1,256}", re.ASCII)
STOP_STATUS = {401, 403, 429}
MAX_BODY = 32 * 1024 * 1024


class Stop(RuntimeError):
    """The collector refuses to make any further requests for this run."""


class Clock:
    def now(self):
        return datetime.now(timezone.utc)

    def sleep(self, seconds):
        time.sleep(seconds)


class _DirectClient:
    def __init__(self, connection_factory=None, *, proxy=None, ssl_context_factory=None):
        self.connection_factory = connection_factory
        self.proxy = _proxy_address(proxy) if proxy is not None else None
        self.ssl_context_factory = ssl_context_factory

    def get(self, url, headers):
        # Deliberately pin the HTTPS origin (direct or one explicit CONNECT proxy). No
        # cookies, alternate origins, redirect following or automatic retries.
        if self.connection_factory is None:
            from http.client import HTTPSConnection
            factory = HTTPSConnection
        else:
            factory = self.connection_factory

        root = f"https://{HOST}/tiingo/daily/"
        if not url.startswith(root):
            raise Stop("endpoint not allowed")
        path = url.removeprefix(f"https://{HOST}")
        if not re.fullmatch(r"/tiingo/daily/[A-Z0-9][A-Z0-9.-]{0,31}/prices\?startDate=\d{4}-\d{2}-\d{2}&endDate=\d{4}-\d{2}-\d{2}", path):
            raise Stop("endpoint not allowed")
        if self.proxy:
            if self.ssl_context_factory is None:
                from ssl import create_default_context
                context = create_default_context()  # system trust + SSL_CERT_FILE
            else:
                context = self.ssl_context_factory()
            if not context.check_hostname or context.verify_mode != 2:
                raise Stop("verified TLS is required")
            conn = factory(*self.proxy, timeout=30, context=context)
        else:
            conn = factory(HOST, timeout=30)
        try:
            if self.proxy:
                conn.set_tunnel(HOST, 443)  # Do not pass authorization in CONNECT.

            conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            body = response.read(MAX_BODY + 1)
            if len(body) > MAX_BODY:
                raise Stop("response size limit exceeded")
            return response.status, body, response.getheader("Retry-After")
        finally:
            conn.close()


def _proxy_from_env(env):
    upper, lower = env.get("HTTPS_PROXY"), env.get("https_proxy")
    if upper == "":
        upper = None
    if lower == "":
        lower = None
    if upper is not None and lower is not None and upper != lower:
        raise Stop("conflicting HTTPS_PROXY and https_proxy settings")
    return upper if upper is not None else lower


def _proxy_address(value):
    try:
        parts = urlsplit(value)
        if (parts.scheme != "http" or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.path not in ("", "/")
                or parts.query or parts.fragment
                or not re.fullmatch(r"[a-z0-9.:-]+", parts.hostname, re.ASCII)
                or (parts.port is not None and not 1 <= parts.port <= 65535)):
            raise ValueError
        return parts.hostname, parts.port or 80
    except (ValueError, TypeError):
        raise Stop("invalid explicit HTTP CONNECT proxy") from None


def _key_file(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            info = os.fstat(fh.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o177):
                raise Stop("key file must be a regular owner-only file")
            value = fh.read(259).decode("ascii").removesuffix("\n").removesuffix("\r")
            if not KEY.fullmatch(value):
                raise Stop("invalid key file contents")
            return value
    except (OSError, UnicodeError):
        raise Stop("key file unavailable or invalid") from None


def _utc(now):
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise Stop("invalid clock")
    return now.astimezone(timezone.utc)


def _stamp(now):
    return _utc(now).isoformat().replace("+00:00", "Z")


def _iso_date(value):
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError
        return parsed
    except (ValueError, TypeError):
        raise Stop("dates must be YYYY-MM-DD") from None


def _priority(rows):
    if not isinstance(rows, list):
        raise Stop("queue must be a JSON array")
    counts = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"symbol", "form4_events", "other_events"}:
            raise Stop("unexpected queue fields")
        symbol = row["symbol"]
        values = row["form4_events"], row["other_events"]
        if (not isinstance(symbol, str) or not symbol.isascii()
                or not TICKER.fullmatch(symbol.upper())
                or any(type(n) is not int or n < 0 for n in values)):
            raise Stop("invalid queue row")
        symbol = symbol.upper()
        if symbol in counts:
            raise Stop("duplicate queue symbol")
        counts[symbol] = values
    return [dict(symbol=s, form4_events=counts[s][0], other_events=counts[s][1])
            for s in sorted(counts, key=lambda s: (-counts[s][0], -counts[s][1], s))]


def _atomic_json(path, data):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(data, tmp, indent=2, sort_keys=True)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _state(path):
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"last_request": None, "months": {}, "recent_requests": []}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) not in ({"last_request", "months"}, {"last_request", "months", "recent_requests"}):
            raise ValueError
        last = data["last_request"]
        if (last is None or _stamp(datetime.fromisoformat(last)) != last
                or not isinstance(data["months"], dict) or not data["months"]):
            raise ValueError
        all_months = data["months"]
        for month, symbols in all_months.items():
            if (not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", month, re.ASCII)
                    or month > last[:7] or not isinstance(symbols, list)
                    or not 1 <= len(symbols) <= MONTHLY_SYMBOL_BUDGET
                    or any(not isinstance(x, str) or not TICKER.fullmatch(x) for x in symbols)
                    or len(set(symbols)) != len(symbols)):
                raise ValueError
        if last[:7] not in all_months:
            raise ValueError
        # Earlier versions used fixed 120s spacing and kept only the latest
        # reservation; conservatively budget a full legacy day's requests.
        recent = data.setdefault("recent_requests", [last] * 720)
        if (not isinstance(recent, list) or not 1 <= len(recent) <= 1000
                or any(_stamp(datetime.fromisoformat(v)) != v for v in recent)
                or sorted(recent, key=datetime.fromisoformat) != recent or recent[-1] != last):
            raise ValueError
        return data
    except (ValueError, TypeError, Stop):
        raise Stop("invalid quota state; do not reset and retry") from None


def _safe_output(path):
    resolved = Path(path).resolve()
    markers = (p / ".git" for p in (resolved, *resolved.parents))
    if any(marker.is_file() or (marker / "HEAD").is_file() for marker in markers):
        raise Stop("refusing to store fixture or quota files inside a Git repository")
    return resolved


def _backoff(retry_after, now):
    try:
        if isinstance(retry_after, str) and re.fullmatch(r"[0-9]{1,12}", retry_after, re.ASCII):
            seconds = int(retry_after)
        else:
            seconds = (_utc(parsedate_to_datetime(retry_after)) - now).total_seconds()
        return min(600, max(10, seconds))
    except (ValueError, TypeError, OverflowError, Stop):
        return 10


def _resume_symbols(root, start, end, symbols):
    root = Path(root)
    if not root.is_dir():
        raise Stop("fixtures root must exist and be a directory")
    manifests = [root / "manifest.json", *sorted(root.glob("*/manifest.json"))]
    verified = {}
    for path in manifests:
        if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if (manifest["start_date"], manifest["end_date"]) != (start, end):
                continue
            entries = manifest["files"]
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                symbol = entry.get("symbol")
                status = entry.get("http_status")
                if not isinstance(symbol, str) or symbol not in symbols or type(status) is not int or status not in (200, 404):
                    continue
                rel = "raw/" + symbol + ".json"
                expected_url = (f"https://{HOST}/tiingo/daily/{symbol}/prices?"
                                f"startDate={start}&endDate={end}")
                if entry.get("path") != rel or entry.get("url") != expected_url:
                    continue
                raw = path.parent / rel
                if raw.is_symlink() or raw.parent.is_symlink() or not raw.is_file():
                    continue
                with raw.open("rb") as fh:
                    body = fh.read(MAX_BODY + 1)
                if (len(body) <= MAX_BODY and len(body) == entry.get("bytes")
                        and hashlib.sha256(body).hexdigest() == entry.get("sha256")):
                    # A verified success supersedes an older not-found result.
                    verified[symbol] = min(status, verified.get(symbol, status))
        except (OSError, UnicodeError, ValueError, KeyError, TypeError):
            continue
    return verified


def collect(queue, start_date, end_date, out, state_dir, *, env=None, client=None, clock=None, key_file=None,
            fixtures_root=None, spacing_seconds=120, max_symbols_per_run=None):
    """Collect a pre-ordered queue into a new output directory; injected test dependencies."""
    env = os.environ if env is None else env
    key = env.get(KEY_ENV) if key_file is None else _key_file(key_file)
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise Stop(f"missing or invalid {KEY_ENV}")
    if (type(spacing_seconds) is not int or not 72 <= spacing_seconds <= timedelta.max.days * 86400):
        raise Stop("spacing must be an integer of at least 72 seconds")
    interval = timedelta(seconds=spacing_seconds)
    if max_symbols_per_run is not None and (type(max_symbols_per_run) is not int or max_symbols_per_run < 1):
        raise Stop("max symbols per run must be a positive integer")
    if _iso_date(start_date) > _iso_date(end_date):
        raise Stop("date window is reversed")
    priority = _priority(queue)
    symbols = [row["symbol"] for row in priority]
    if not priority:
        raise Stop("empty queue")
    out, state_dir = _safe_output(out), _safe_output(state_dir)
    if out == state_dir or out in state_dir.parents or state_dir in out.parents:
        raise Stop("output and quota directories must be separate")
    # Refuse surprising credential aliases in data that would otherwise persist.
    def safe_text(s):
        if key in s:
            raise Stop("credential matched output metadata; no sensitive data saved")

    for value in [*symbols, start_date, end_date, str(out), str(state_dir)]:
        safe_text(value)
    key_bytes = key.encode("ascii")
    headers = {
        "Authorization": "Token " + key,
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "User-Agent": "WallStreetIntelligence-fixture-collector",
    }
    clock = Clock() if clock is None else clock
    proxy = _proxy_from_env(env)
    client = _DirectClient(proxy=proxy) if client is None else client
    import fcntl

    state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (state_dir / "quota.lock").open("ab") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("another collector holds the quota lock") from None
        state_path = state_dir / "quota.json"
        state = _state(state_path)
        already_fetched = (_resume_symbols(fixtures_root, start_date, end_date, set(symbols))
                           if fixtures_root is not None else {})
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        raw = out / "raw"
        raw.mkdir(mode=0o700)
        unpriced = {s for s, status in already_fetched.items() if status == 404}
        manifest = {
            "label": "REAL PRICE DATA; SOURCE FORMAT UNVERIFIED",
            "collection_status": "PARTIAL",
            "start_date": start_date,
            "end_date": end_date,
            "priority_queue": priority,
            "files": [],
            "skipped_verified_symbols": [s for s in symbols if s in already_fetched],
            "skipped_unpriced_symbols": [s for s in symbols if s in unpriced],
            "requests_attempted": 0,
        }

        def checkpoint():
            _atomic_json(out / "manifest.json", manifest)

        checkpoint()
        for symbol in symbols:
            if symbol in already_fetched:
                continue
            if max_symbols_per_run is not None and manifest["requests_attempted"] >= max_symbols_per_run:
                manifest["collection_status"] = "RUN_SYMBOL_LIMIT_REACHED"
                checkpoint()
                return manifest
            now = _utc(clock.now())
            last = state["last_request"]
            if last is not None:
                last_time = datetime.fromisoformat(last)
                if now < last_time:
                    raise Stop("clock moved backwards")
                wait = (last_time + interval - now).total_seconds()
                if wait > 0:
                    clock.sleep(wait)
                    now = _utc(clock.now())
                    if now < last_time + interval:
                        raise Stop("clock did not enforce pacing")
            recent = [datetime.fromisoformat(v) for v in state["recent_requests"]]
            recent = [v for v in recent if v > now - timedelta(days=1)]
            if len(recent) >= 1000:
                next_slot = recent[0] + timedelta(days=1)
                clock.sleep((next_slot - now).total_seconds())
                now = _utc(clock.now())
                if now < next_slot:
                    raise Stop("clock did not enforce daily quota")
                recent = [v for v in recent if v > now - timedelta(days=1)]
            month_symbols = state["months"].setdefault(now.strftime("%Y-%m"), [])
            if symbol not in month_symbols:
                if len(month_symbols) == MONTHLY_SYMBOL_BUDGET:
                    manifest["collection_status"] = "MONTHLY_SYMBOL_BUDGET_REACHED"
                    checkpoint()
                    return manifest
                month_symbols.append(symbol)
            url = (f"https://{HOST}/tiingo/daily/{symbol}/prices?"
                   f"startDate={start_date}&endDate={end_date}")
            fetched_at = _stamp(now)
            safe_text(url)
            safe_text(fetched_at)
            state["last_request"] = fetched_at
            state["recent_requests"] = [_stamp(v) for v in recent] + [fetched_at]
            _atomic_json(state_path, state)  # reserve even if request crashes or is rejected
            manifest["requests_attempted"] += 1
            checkpoint()
            try:
                status, body, retry_after = client.get(url, headers)
            except Exception:
                raise Stop("request failed; no automatic retry") from None
            if type(status) is not int or not 100 <= status <= 599 or type(body) is not bytes or len(body) > MAX_BODY:
                raise Stop("invalid transport response")
            if key_bytes in body:
                # A response echoing a credential may not be written verbatim.
                if status in STOP_STATUS:
                    clock.sleep(_backoff(retry_after, _utc(clock.now())))
                raise Stop("response withheld because it contained a credential")
            filename = f"{symbol}.json"
            with (raw / filename).open("xb") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            entry = {
                "path": "raw/" + filename, "symbol": symbol,
                "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body),
                "url": url, "fetched_at_utc": fetched_at, "http_status": status,
            }
            if status == 404:
                entry["outcome"] = "UNPRICED_NOT_FOUND"
                unpriced.add(symbol)
            manifest["files"].append(entry)
            checkpoint()
            if status in STOP_STATUS:
                clock.sleep(_backoff(retry_after, _utc(clock.now())))
                raise Stop(f"HTTP {status}; backed off and stopped")
            if status not in (200, 404):
                raise Stop(f"unexpected HTTP {status}; stopped")
        manifest["collection_status"] = "COMPLETE_WITH_UNPRICED" if unpriced else "COMPLETE"
        checkpoint()
        return manifest


def main(argv=None):
    """Run only after separate authorization; the v0.12 test suite never calls this."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, type=Path,
                        help="JSON rows: symbol, form4_events, other_events; pre-register before runs")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--out", required=True, type=Path, help="a new output directory outside Git")
    parser.add_argument("--state-dir", required=True, type=Path,
                        help="persistent quota directory; keep with fixtures, reuse for every run")
    parser.add_argument("--fixtures-root", type=Path,
                        help="existing directory with fixture manifest(s); resume verified HTTP 200s and terminal 404s")
    parser.add_argument("--key-file", type=Path,
                        help="owner-only regular file; overrides TIINGO_API_KEY")
    parser.add_argument("--spacing-seconds", type=int, default=120, help="default 120; minimum 72")
    parser.add_argument("--max-symbols-per-run", type=int)
    args = parser.parse_args(argv)
    try:
        queue = json.loads(args.queue.read_text(encoding="utf-8"))
        manifest = collect(queue, args.start_date, args.end_date, args.out,
                           args.state_dir, key_file=args.key_file, fixtures_root=args.fixtures_root,
                           spacing_seconds=args.spacing_seconds, max_symbols_per_run=args.max_symbols_per_run)
    except Stop as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (ValueError, OSError):
        # No external text, paths, HTTP response or request object in errors.
        print("invalid queue or fixture storage unavailable", file=sys.stderr)
        return 1
    print(f"{manifest['collection_status']}: {manifest['requests_attempted']} attempted")
    return 0 if manifest["collection_status"] in ("COMPLETE", "COMPLETE_WITH_UNPRICED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
