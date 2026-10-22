#!/usr/bin/env python3
"""Look up bibliographic metadata on Crossref (run inside GitHub Actions, which has internet access).

Input: JSON file with a list of {"key": str, "doi": str} or {"key": str, "query": str}.
Output: one JSON per key in --out with the Crossref record(s) (top 3 candidates for free-text queries).
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = "kaggle-runner-bib/1.0 (mailto:noreply@example.org)"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def slim(m):
    keep = ("DOI", "title", "author", "container-title", "short-container-title", "published-print",
            "published-online", "issued", "volume", "issue", "page", "article-number", "publisher", "type",
            "event", "ISBN", "URL")
    out = {k: m.get(k) for k in keep if k in m}
    if "author" in out:
        out["author"] = [{"given": a.get("given"), "family": a.get("family"), "name": a.get("name")} for a in out["author"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(a.items).read_text())
    for it in items:
        key = it["key"]
        rec = {"key": key, "input": it}
        try:
            if it.get("doi"):
                m = get("https://api.crossref.org/works/" + urllib.parse.quote(it["doi"]))["message"]
                rec["match"] = slim(m)
            else:
                q = urllib.parse.quote(it["query"])
                res = get(f"https://api.crossref.org/works?query.bibliographic={q}&rows=3")["message"]["items"]
                rec["candidates"] = [slim(m) for m in res]
        except Exception as exc:  # keep going
            rec["error"] = repr(exc)
        (out / f"{key}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(key, "ok" if "error" not in rec else rec["error"], flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
