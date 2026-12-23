"""
McDonald's omega from a fitted one-factor model (Appendix B).

a22_dimensionality.py approximates omega from first-principal-component loadings
(0.74 on the primary sample). This script fits a one-factor model to the same
sub-scores in two ways, maximum likelihood and iterated principal axis, and
reports omega from those loadings.

It needs only the Python standard library and data/sme_raw.xlsx.
Usage: python3 analysis/a29_one_factor_omega.py
"""
import math
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "sme_raw.xlsx"
OUT = HERE / "results_primary" / "a29_one_factor_omega.txt"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
FREQ = {"Not At all": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Very Often": 4}
AWARE = {"Not Aware": 0, "Slightly Aware": 1, "Somewhat Aware": 2, "Moderately Aware": 3, "Very Aware": 4}
AGREE = {"Strongly Disagree": 1, "Disagree": 2, "Neutral": 3, "Agree": 4, "Strongly Agree": 5}


def read_rows(path):
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        shared = ["".join(t.text or "" for t in si.iter(NS + "t"))
                  for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]

    def index(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group(0):
            n = n * 26 + ord(ch) - 64
        return n - 1

    rows = []
    for _, r in ET.iterparse(z.open("xl/worksheets/sheet1.xml")):
        if r.tag != NS + "row":
            continue
        d = {}
        for c in r.findall(NS + "c"):
            v, kind = c.find(NS + "v"), c.get("t")
            if kind == "s" and v is not None:
                d[index(c.get("r"))] = shared[int(v.text)]
            elif kind == "inlineStr":
                d[index(c.get("r"))] = "".join(t.text or "" for t in c.iter(NS + "t"))
            elif v is not None:
                d[index(c.get("r"))] = v.text
        rows.append(d)
        r.clear()
    return rows


def sub_scores(rows):
    """Four sub-scores on 0-1, the blank-AI flag, and the four unused agreement items."""
    head, data = rows[0], rows[2:]
    find = lambda s: next(i for i in sorted(head) if s.lower() in head[i].lower())
    use, aware = find("Natural Language Processing"), find("awareness of the following AI technologies")
    benefit, agree = find("benefits do you think AI could bring"), find("rate your level of agreement")
    out = []
    for d in data:
        u = sum(FREQ.get(d.get(i), 0) > 0 for i in range(use, use + 9))
        a = sum(AWARE.get(d.get(i), 0) for i in range(aware, aware + 10)) / 10
        b = sum(d.get(i) not in (None, "") for i in range(benefit, benefit + 8))
        items = [AGREE.get(d.get(i), 3) for i in range(agree, agree + 5)]
        fifth = (sum(items[1:]) / 4 - 1) / 4
        out.append(((u / 9, a / 4, b / 8, (items[0] - 1) / 4, fifth), u == 0 and a == 0 and b == 0))
    return out


def corr(X):
    k, Z = len(X), []
    for x in X:
        m = sum(x) / len(x)
        Z.append([v - m for v in x])
    s = [math.sqrt(sum(v * v for v in z)) for z in Z]
    return [[sum(p * q for p, q in zip(Z[i], Z[j])) / (s[i] * s[j]) for j in range(k)] for i in range(k)]


def alpha(X):
    def var(x):
        m = sum(x) / len(x)
        return sum((v - m) ** 2 for v in x) / (len(x) - 1)
    k = len(X)
    return k / (k - 1) * (1 - sum(map(var, X)) / var([sum(t) for t in zip(*X)]))


def first_vector(M):
    v = [1.0] * len(M)
    for _ in range(5000):
        w = [sum(a * b for a, b in zip(row, v)) for row in M]
        s = math.sqrt(sum(x * x for x in w))
        w = [x / s for x in w]
        if max(abs(a - b) for a, b in zip(v, w)) < 1e-13:
            break
        v = w
    return s, w


def omega(load):
    return sum(load) ** 2 / (sum(load) ** 2 + sum(1 - x * x for x in load))


def principal_component(R):
    e, v = first_vector(R)
    return [math.sqrt(e) * x for x in v]


def principal_axis(R):
    k, h = len(R), [0.5] * len(R)
    for _ in range(5000):
        e, v = first_vector([[h[i] if i == j else R[i][j] for j in range(k)] for i in range(k)])
        f = [math.sqrt(e) * x for x in v]
        if max(abs(x * x - y) for x, y in zip(f, h)) < 1e-10:
            break
        h = [x * x for x in f]
    return f


def maximum_likelihood(R):
    """EM for a one-factor model on a correlation matrix."""
    k, l, u = len(R), [0.6] * len(R), [0.6] * len(R)
    for _ in range(200000):
        d = 1 + sum(a * a / p for a, p in zip(l, u))
        b = [a / p / d for a, p in zip(l, u)]
        Rb = [sum(R[i][j] * b[j] for j in range(k)) for i in range(k)]
        e = 1 - sum(p * q for p, q in zip(b, l)) + sum(p * q for p, q in zip(b, Rb))
        n = [x / e for x in Rb]
        v = [max(R[i][i] - n[i] * Rb[i], 1e-6) for i in range(k)]
        done = max(abs(p - q) for p, q in zip(n + v, l + u)) < 1e-11
        l, u = n, v
        if done:
            break
    return l


def main():
    rows, lines = sub_scores(read_rows(RAW)), []
    primary = [r for r, blank in rows if not blank]
    for label, sample, k in (("Primary sample, four sub-scores", primary, 4),
                             ("All respondents, four sub-scores", [r for r, _ in rows], 4),
                             ("Primary sample, with the fifth dimension of Section 4.9.4", primary, 5)):
        X = [[r[i] for r in sample] for i in range(k)]
        R = corr(X)
        lines.append(f"{label} (n = {len(sample):,}): Cronbach's alpha {alpha(X):.3f}")
        for name, fit in (("first principal component (as in a22)", principal_component),
                          ("one-factor model, principal axis", principal_axis),
                          ("one-factor model, maximum likelihood", maximum_likelihood)):
            f = fit(R)
            lines.append(f"   omega {omega(f):.3f}  {name}; loadings " + ", ".join(f"{x:.2f}" for x in f))
    lines.append("Loadings are in the order: tool adoption, awareness, perceived benefit, self-assessment, (fifth dimension).")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
