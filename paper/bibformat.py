"""Format Crossref records as MDPI (ACS-style) references for the manuscript builder markup.

Journal:     Family, G.; Family, G. Title. *Abbrev.* **Year**, *Vol*, pages. https://doi.org/...
Proceedings: Family, G.; ... Title. In *Proceedings Title*; Publisher: City, Country, Year; pp. x–y. https://doi.org/...
"""
import glob
import html
import json
import os
import re

ABBREV = {
    "The Annals of Applied Statistics": "Ann. Appl. Stat.",
    "Journal of the ACM": "J. ACM",
    "Foundations and Trends® in Machine Learning": "Found. Trends Mach. Learn.",
    "Sensors": "Sensors",
    "Internet of Things": "Internet Things",
    "Electronics": "Electronics",
    "IEEE Access": "IEEE Access",
    "Machine Learning": "Mach. Learn.",
    "Nature": "Nature",
    "IEEE Transactions on Evolutionary Computation": "IEEE Trans. Evol. Comput.",
    "IEEE Internet of Things Journal": "IEEE Internet Things J.",
    "Future Internet": "Future Internet",
    "IoT": "IoT",
    "Digital Threats: Research and Practice": "Digit. Threats Res. Pract.",
    "ACM Transactions on Information and System Security": "ACM Trans. Inf. Syst. Secur.",
    "Information Fusion": "Inf. Fusion",
    "Annals of Telecommunications": "Ann. Telecommun.",
    "IEEE Transactions on Consumer Electronics": "IEEE Trans. Consum. Electron.",
    "Computers, Materials & Continua": "Comput. Mater. Contin.",
    "Computers, Materials &amp; Continua": "Comput. Mater. Contin.",
    "Biometrika": "Biometrika",
    "Journal of Statistical Planning and Inference": "J. Stat. Plan. Inference",
    "Cybersecurity": "Cybersecurity",
    "IEEE Communications Surveys & Tutorials": "IEEE Commun. Surv. Tutor.",
    "IEEE Communications Surveys &amp; Tutorials": "IEEE Commun. Surv. Tutor.",
    "Applied Sciences": "Appl. Sci.",
    "Computers & Security": "Comput. Secur.",
    "Computers &amp; Security": "Comput. Secur.",
    "Discover Internet of Things": "Discov. Internet Things",
    "IEEE Security & Privacy": "IEEE Secur. Priv.",
    "IEEE Security &amp; Privacy": "IEEE Secur. Priv.",
    "Statistics in Medicine": "Stat. Med.",
}


def _initials(given):
    if not given:
        return ""
    parts = re.split(r"[\s]+", given.strip())
    out = []
    for p in parts:
        if "-" in p:
            out.append("-".join(q[0] + "." for q in p.split("-") if q))
        elif p.endswith(".") and len(p) <= 3:
            out.append(p)
        else:
            out.append(p[0] + ".")
    return "".join(out)


def authors(m, max_n=None):
    au = m.get("author") or []
    names = []
    for a in au:
        if a.get("family"):
            fam = a["family"]
            if fam.isupper():
                fam = fam.title()
            names.append(f"{fam}, {_initials(a.get('given'))}".rstrip(", "))
        elif a.get("name"):
            names.append(a["name"])
    if max_n and len(names) > max_n:
        names = names[:max_n] + ["et al"]
    return "; ".join(names)


def year(m):
    for k in ("published-print", "published-online", "issued"):
        if m.get(k) and m[k].get("date-parts") and m[k]["date-parts"][0][0]:
            return m[k]["date-parts"][0][0]
    return None


def clean(t):
    t = html.unescape(t or "")
    t = re.sub(r"<[^>]+>", "", t)            # strip JATS/HTML tags
    t = re.sub(r"\s+", " ", t).strip()
    if t.isupper():
        t = t.capitalize()
    return t


def _end(au):
    return au if au.endswith(".") else au + "."


def fmt(m):
    au = authors(m)
    t = clean((m.get("title") or [""])[0]).rstrip(".")
    c = clean((m.get("container-title") or [""])[0])
    y = year(m)
    v = m.get("volume")
    pages = (m.get("page") or m.get("article-number") or "").replace("-", "–")
    doi = m.get("DOI")
    typ = m.get("type")
    tail = f" https://doi.org/{doi}" if doi else ""
    if typ == "journal-article":
        j = ABBREV.get(c, c)
        s = f"{_end(au)} {t}. *{j}* **{y}**"
        if v:
            s += f", *{v}*"
        if pages:
            s += f", {pages}"
        return s + "." + tail
    if typ in ("proceedings-article", "book-chapter"):
        s = f"{_end(au)} {t}. In *{c}*; {y}"
        if pages:
            s += f"; pp. {pages}"
        return s + "." + tail
    return f"{_end(au)} {t}. {c} **{y}**." + tail


def load_records(root):
    recs = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        d = json.load(open(f))
        if "match" in d:
            recs[d["key"]] = d["match"]
        elif d.get("candidates"):
            recs.setdefault(d["key"] + "__candidates", d["candidates"])
    return recs
