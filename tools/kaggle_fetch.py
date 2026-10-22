#!/usr/bin/env python3
"""Check a pushed experiment on Kaggle and download its log and outputs when it has finished.

Usage: python tools/kaggle_fetch.py <name> --out DIR [--wait-minutes N] [--max-file-mb M]

Writes DIR/status.json always. When the run is finished (complete or error), also downloads
the kernel log and output files into DIR, dropping files larger than --max-file-mb
(their names and sizes are listed in DIR/status.json).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

FINISHED = {"complete", "error", "cancelacknowledged", "cancelrequested"}
# Only small result files come back by default; data products (e.g. .parquet, .npy) stay on Kaggle
# and are reused by later kernels through `kernels` sources.
DEFAULT_PATTERN = r".*\.(json|csv|txt|log|md|png|pdf|svg|tex|html)$"


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def failure_message(kernel):
    """The session's failure message (only exposed through the Python API, not the CLI text)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        r = api.kernels_status(kernel)
        return getattr(r, "failure_message", None)
    except Exception as exc:  # informational only
        return f"(could not read failure message: {exc!r})"


def get_status(kernel):
    code, out = run(["kaggle", "kernels", "status", kernel])
    m = re.search(r'status\s+"?([A-Za-z_.]+)"?', out)
    raw = m.group(1) if m else "unknown"
    status = raw.split(".")[-1].lower()  # e.g. KernelWorkerStatus.COMPLETE -> complete
    if status == "error":
        out += "\nfailure_message: " + str(failure_message(kernel))
    return status, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait-minutes", type=float, default=0)
    ap.add_argument("--max-file-mb", type=float, default=40)
    args = ap.parse_args()

    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    kernel = f"{user}/kr-{args.name}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + args.wait_minutes * 60
    status, status_out = get_status(kernel)
    while status not in FINISHED and time.time() < deadline:
        time.sleep(60)
        status, status_out = get_status(kernel)

    record = {
        "experiment": args.name,
        "kernel": kernel,
        "url": f"https://www.kaggle.com/code/{kernel}",
        "status": status,
        "status_output": status_out,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [],
        "dropped_large_files": [],
    }

    if status in FINISHED:
        dl = out / "kaggle_output"
        dl.mkdir(exist_ok=True)
        pattern = DEFAULT_PATTERN
        cfg_path = Path("experiments") / args.name / "experiment.json"
        if cfg_path.exists():
            pattern = json.loads(cfg_path.read_text()).get("fetch_pattern", DEFAULT_PATTERN)
        record["fetch_pattern"] = pattern
        code, dl_out = run(["kaggle", "kernels", "output", kernel, "-p", str(dl), "-o",
                            "--file-pattern", pattern])
        record["download_output"] = dl_out[-4000:]
        limit = args.max_file_mb * 1024 * 1024
        for p in sorted(dl.rglob("*")):
            if not p.is_file():
                continue
            size = p.stat().st_size
            rel = p.relative_to(dl).as_posix()
            if size > limit:
                record["dropped_large_files"].append({"file": rel, "bytes": size})
                p.unlink()
            else:
                record["files"].append({"file": rel, "bytes": size})

    if status == "unknown":
        print("::error::status check for " + args.name + " failed: " + status_out.replace("\n", " | ")[:900], flush=True)
    (out / "status.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ("experiment", "status", "url")}, indent=2))
    print(status_out)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(f"### `{args.name}`: **{status}**\n\n{record['url']}\n\n")
            if record["files"]:
                fh.write("Files: " + ", ".join(f["file"] for f in record["files"][:50]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
