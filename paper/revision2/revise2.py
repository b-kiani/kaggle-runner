"""Round-2 revision of IoT-4746968. usage: python3 revise2.py marked|clean OUT.xml  (reads the reviewed document.xml)"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from edit2 import Doc  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")
RV = os.path.join(ROOT, "analysis", "revision2")
SRC = os.environ.get("MS_XML", "/home/claude/rev/un/word/document.xml")
d = Doc(open(SRC, encoding="utf-8").read(), mark=sys.argv[1] == "marked")
T, B = "MDPI31text", "MDPI38bullet"
DSN = {"ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024", "ciciiot2025": "CIC IIoT 2025", "toniot": "ToN-IoT"}
DS = list(DSN)[:3]


def js(name):
    p = os.path.join(RV, name)
    return json.load(open(p)) if os.path.exists(p) else None


TB = js("tables.json")
CERT = {k: js(f"cert_{k}.json") for k in DS}
ROWS = pd.read_csv(os.path.join(ROOT, "analysis/out/rows.csv"))


def sig(x):
    """three significant digits, thousands separator"""
    if x >= 1000:
        return f"{x:,.0f}"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


exec(open(os.path.join(HERE, "part1_method.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "part2_results.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "part3_evasion.py"), encoding="utf-8").read())
exec(open(os.path.join(HERE, "part4_front.py"), encoding="utf-8").read())

open(sys.argv[2], "w", encoding="utf-8").write(d.xml())
print("edits", d.n_edits, "blocks", len(d.items), "pending", d.xml().count('w:highlight w:val="cyan"'))
