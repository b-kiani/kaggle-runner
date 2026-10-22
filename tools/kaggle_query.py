#!/usr/bin/env python3
"""Run read-only Kaggle CLI queries listed in $QUERIES (separated by ';') and save each output.

Only read-only subcommands are allowed, and arguments are passed without a shell.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ALLOWED = {
    ("datasets", "list"), ("datasets", "files"), ("datasets", "metadata"),
    ("kernels", "list"), ("kernels", "status"), ("kernels", "files"),
    ("competitions", "list"), ("competitions", "files"),
    ("models", "list"), ("models", "get"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = [q.strip() for q in os.environ.get("QUERIES", "").split(";") if q.strip()]
    index = []
    for i, q in enumerate(queries):
        parts = shlex.split(q)
        if parts == ["quota"]:
            pass
        elif len(parts) < 2 or (parts[0], parts[1]) not in ALLOWED:
            index.append({"i": i, "query": q, "error": "not an allowed read-only command"})
            continue
        if parts[:2] == ["datasets", "metadata"] and "-p" not in parts:
            parts += ["-p", str(out / f"meta_{i:02d}")]
        proc = subprocess.run(["kaggle", *parts], capture_output=True, text=True, timeout=300)
        text = (proc.stdout + proc.stderr).strip()
        name = f"{i:02d}_" + re.sub(r"[^a-zA-Z0-9]+", "_", q)[:80] + ".txt"
        (out / name).write_text(f"$ kaggle {q}\n\n{text}\n")
        index.append({"i": i, "query": q, "file": name, "returncode": proc.returncode})
        print(f"$ kaggle {q}\n{text[:3000]}\n", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
