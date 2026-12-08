"""Bars as comparable keys and the alignment of two readings bar by bar.

The same functions as in omr-vote's merge.py (key, length_ok, dist, align, fmt), which
the reader's evaluation and adaptation use to lay a reading next to another text.
"""
from difflib import SequenceMatcher
from fractions import Fraction

BAR = Fraction(3, 2)  # bar length in quarter lengths
BARS = {BAR}  # all valid bar lengths
GAP = 0.65


def key(mm):
    """Canonical, hashable form of a measure (rests merged, ties dropped)."""
    out = []
    for on, p, du, *_rest in mm:
        if p is None and out and out[-1][1] is None:
            out[-1] = (out[-1][0], None, out[-1][2] + du)
        else:
            out.append((on, p, du))
    if all(p is None for _o, p, _d in out):
        return ("R",)
    return tuple(out)


def length_ok(k):
    if k == ("R",):
        return True
    return sum(d for _o, _p, d in k) in BARS and k[0][0] == 0


def dist(a, b):
    if a == b:
        return 0.0
    if a == ("R",) or b == ("R",):
        return 1.0
    pa = [x[1] for x in a if x[1] is not None]
    pb = [x[1] for x in b if x[1] is not None]
    ra = [(x[0], x[1] is None) for x in a]
    rb = [(x[0], x[1] is None) for x in b]
    sp = SequenceMatcher(None, pa, pb, autojunk=False).ratio()
    sr = SequenceMatcher(None, ra, rb, autojunk=False).ratio()
    return 1.0 - (0.7 * sp + 0.3 * sr)


def align(reading, template):
    """Return list idx[bar] = measure index in reading or None."""
    n, m = len(reading), len(template)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, arg = INF, None
            if i > 0 and j > 0:
                c = D[i - 1][j - 1] + dist(reading[i - 1], template[j - 1])
                if c < best:
                    best, arg = c, "M"
            if i > 0 and D[i - 1][j] + GAP < best:
                best, arg = D[i - 1][j] + GAP, "I"   # extra measure
            if j > 0 and D[i][j - 1] + GAP < best:
                best, arg = D[i][j - 1] + GAP, "D"   # missing measure
            D[i][j], B[i][j] = best, arg
    idx = [None] * m
    i, j = n, m
    while i > 0 or j > 0:
        a = B[i][j]
        if a == "M":
            idx[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif a == "I":
            i -= 1
        else:
            j -= 1
    return idx, D[n][m]


def fmt(k):
    if k == ("R",):
        return "R"
    names = "C C# D D# E F F# G G# A A# B".split()
    out = []
    for on, p, du in k:
        s = "r" if p is None else f"{names[p % 12]}{p // 12 - 1}"
        out.append(f"{s}/{du}")
    return " ".join(out)



NAMES = "C C# D D# E F F# G G# A A# B".split()


def fmt_to_events(f):
    """fmt string -> events with cumulative onsets, no ties."""
    if not f or f == "R":
        return []
    out = []
    on = Fraction(0)
    import re
    for tok in f.split():
        m = re.fullmatch(r"(r|[A-G]#?-?\d)/(.+)", tok)
        if not m:
            return None
        nm, du = m.group(1), m.group(2)
        du = Fraction(du)
        if nm == "r":
            p = None
        else:
            mo = re.fullmatch(r"([A-G]#?)(-?\d)", nm)
            p = NAMES.index(mo.group(1)) + 12 * (int(mo.group(2)) + 1)
        out.append((on, p, du, False))
        on += du
    return out
