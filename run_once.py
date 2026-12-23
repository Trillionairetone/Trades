"""Run the pre-registered Tiingo price sample once, then upload results to the private bucket.

Order of work:
1. Check the pinned SHA-256 of the collector and the queue. Stop on any mismatch.
2. Check the bucket settings and write a small preflight object, so a bucket
   problem stops the run before any Tiingo request is made.
3. Copy the two files into a fresh work directory outside Git and run the exact
   pre-registered command there. The key is read by the collector from
   TIINGO_API_KEY and is never printed, logged or uploaded by this script.
4. Upload every file under run1/ and quota/, the collector log (key scrubbed)
   and a SHA-256 manifest. Exit with the collector's exit code.
No strategy code, returns, signals or trading.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PINNED = {
    "collect_tiingo_prices.py": "1d8a9fef0ff34f359c5ce20f0b2397e09a7f901ef020a6a0d4428ce35223d913",
    "queue_2022-01-03_2026-12-22.json": "800170c373d70dc6dcd90cb27d4c32271582eb6e0695a131bbc49d0fb0ff9e91",
}
COMMAND = [
    sys.executable, "-I", "collect_tiingo_prices.py",
    "--queue", "queue_2022-01-03_2026-12-22.json",
    "--start-date", "2022-01-03", "--end-date", "2026-12-22",
    "--out", "run1", "--state-dir", "quota", "--fixtures-root", ".",
]
BUCKET_VARS = ("WSI_BUCKET", "WSI_S3_ENDPOINT", "WSI_S3_REGION",
               "WSI_S3_ACCESS_KEY_ID", "WSI_S3_SECRET_ACCESS_KEY")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def say(msg):
    print(f"[run_once] {msg}", flush=True)


def s3_client():
    missing = [v for v in BUCKET_VARS if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"bucket settings missing: {', '.join(missing)}; nothing was fetched")
    import boto3
    from botocore.config import Config
    return boto3.client(
        "s3",
        endpoint_url=os.environ["WSI_S3_ENDPOINT"],
        region_name=os.environ["WSI_S3_REGION"],
        aws_access_key_id=os.environ["WSI_S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["WSI_S3_SECRET_ACCESS_KEY"],
        config=Config(s3={"addressing_style": "virtual"}),
    )


def main():
    here = Path(__file__).resolve().parent
    for name, want in PINNED.items():
        got = sha256(here / name)
        if got != want:
            raise SystemExit(f"hash mismatch for {name}: {got}; nothing was fetched")
    say("pinned hashes OK")

    if not os.environ.get("TIINGO_API_KEY"):
        raise SystemExit("TIINGO_API_KEY is not set; nothing was fetched")

    s3 = s3_client()
    bucket = os.environ["WSI_BUCKET"]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    prefix = f"price-sample/{stamp}/"
    s3.put_object(Bucket=bucket, Key=prefix + "PREFLIGHT.txt",
                  Body=b"bucket write OK before any Tiingo request\n")
    say(f"bucket preflight OK, prefix {prefix}")

    work = Path(tempfile.mkdtemp(prefix="wsi_price_sample_"))
    for name in PINNED:
        shutil.copy2(here / name, work / name)
    say("starting collector (about 30 minutes)")
    proc = subprocess.run(COMMAND, cwd=work, capture_output=True, text=True)
    key = os.environ.get("TIINGO_API_KEY", "")
    log = f"exit_code={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n"
    if key:
        log = log.replace(key, "[redacted]")
    (work / "collector_log.txt").write_text(log)
    say(f"collector exit code {proc.returncode}")

    files = [p for d in ("run1", "quota") if (work / d).exists()
             for p in sorted((work / d).rglob("*")) if p.is_file()]
    files.append(work / "collector_log.txt")
    manifest = {"command": COMMAND[1:], "collector_exit_code": proc.returncode,
                "pinned": PINNED, "files": {}}
    for p in files:
        rel = p.relative_to(work).as_posix()
        body = p.read_bytes()
        if key and key.encode() in body:
            say(f"skipped {rel}: it contains the key")
            manifest["files"][rel] = "SKIPPED_CONTAINS_KEY"
            continue
        s3.put_object(Bucket=bucket, Key=prefix + rel, Body=body)
        manifest["files"][rel] = hashlib.sha256(body).hexdigest()
    s3.put_object(Bucket=bucket, Key=prefix + "MANIFEST.json",
                  Body=json.dumps(manifest, indent=2, sort_keys=True).encode())
    say(f"uploaded {len(manifest['files'])} files and MANIFEST.json")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
