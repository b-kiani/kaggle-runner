#!/usr/bin/env python3
"""Drive the Kaggle bridge from any machine that can reach GitHub (no Kaggle access needed).

  python tools/kr.py push  smoke-test [other-exp ...]
  python tools/kr.py fetch smoke-test [--wait 30]
  python tools/kr.py show  smoke-test

push/fetch dispatch the GitHub Actions workflow, wait for the Actions run to finish,
then pull the `results` branch and print what came back. Uses the `gh` CLI (REST only).
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = "b-kiani/kaggle-runner"
ROOT = Path(__file__).resolve().parent.parent
import os
REF = os.environ.get("KR_REF", "main")
RESULTS = ROOT / ".results"


def gh(*args, check=True):
    proc = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        sys.exit(f"gh api {' '.join(args)} failed:\n{proc.stdout}{proc.stderr}")
    return proc.stdout


def dispatch(workflow, inputs):
    started = datetime.now(timezone.utc)
    fields = ["-X", "POST", f"repos/{REPO}/actions/workflows/{workflow}/dispatches", "-f", f"ref={REF}"]
    for k, v in inputs.items():
        fields += ["-f", f"inputs[{k}]={v}"]
    gh(*fields)
    run = None
    for _ in range(30):
        time.sleep(4)
        runs = json.loads(gh(f"repos/{REPO}/actions/workflows/{workflow}/runs?event=workflow_dispatch&per_page=5"))
        for r in runs.get("workflow_runs", []):
            if datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= started.replace(microsecond=0):
                run = r
                break
        if run:
            break
    if not run:
        sys.exit("Dispatched, but could not find the Actions run.")
    print(f"Actions run {run['id']}: {run['html_url']}", flush=True)
    while run["status"] != "completed":
        time.sleep(10)
        run = json.loads(gh(f"repos/{REPO}/actions/runs/{run['id']}"))
    print(f"Actions run finished: {run['conclusion']}", flush=True)
    if run["conclusion"] != "success":
        jobs = json.loads(gh(f"repos/{REPO}/actions/runs/{run['id']}/jobs"))
        for j in jobs.get("jobs", []):
            for s in j.get("steps", []):
                if s.get("conclusion") not in (None, "success", "skipped"):
                    print(f"  failed step: {s['name']} ({s['conclusion']})")
            notes = json.loads(gh(f"repos/{REPO}/check-runs/{j['id']}/annotations", check=False) or "[]")
            for n in notes if isinstance(notes, list) else []:
                if n.get("annotation_level") == "failure" and "exit code" not in n.get("message", ""):
                    print(f"  error: {n['message']}")
    return run


def pull_results():
    if not RESULTS.exists():
        subprocess.run(["git", "clone", "-q", "--branch", "results", "--single-branch",
                        f"https://github.com/{REPO}.git", str(RESULTS)], check=False)
    else:
        subprocess.run(["git", "-C", str(RESULTS), "pull", "-q", "--ff-only"], check=False)


def show(name):
    base = RESULTS / "results" / name
    for rel in ("push.json", "run/status.json"):
        p = base / rel
        if p.exists():
            data = json.loads(p.read_text())
            keep = {k: data[k] for k in ("ok", "status", "url", "accelerator", "checked_at", "files",
                                         "dropped_large_files", "cli_output") if k in data}
            print(f"--- {name}/{rel}\n{json.dumps(keep, indent=2)}")
    log_dir = base / "run" / "kaggle_output"
    if log_dir.exists():
        for log in log_dir.glob("*.log"):
            print(f"--- {log.name} (last 60 lines)")
            print("\n".join(log_text(log).splitlines()[-60:]))


def log_text(path):
    """Kaggle logs are a JSON list of {stream_name, time, data}; fall back to raw text."""
    raw = path.read_text(errors="replace")
    try:
        return "".join(e.get("data", "") for e in json.loads(raw))
    except Exception:
        return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "fetch", "show", "query"])
    ap.add_argument("names", nargs="+", help="experiment names; for query: TAG then one quoted query per arg")
    ap.add_argument("--wait", type=float, default=0, help="fetch: minutes to keep polling Kaggle")
    a = ap.parse_args()
    names = ",".join(a.names)
    if a.cmd == "query":
        tag, queries = a.names[0], a.names[1:]
        dispatch("kaggle-query.yml", {"tag": tag, "queries": ";".join(queries)})
        pull_results()
        qdir = RESULTS / "results" / "_queries" / tag
        for f in sorted(qdir.glob("*.txt")):
            print(f.read_text()[:6000])
        return
    if a.cmd == "push":
        dispatch("kaggle-push.yml", {"experiments": names})
    elif a.cmd == "fetch":
        dispatch("kaggle-fetch.yml", {"experiments": names, "wait_minutes": str(a.wait)})
    pull_results()
    for n in a.names:
        show(n)


if __name__ == "__main__":
    main()
