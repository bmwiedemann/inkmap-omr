#!/usr/bin/env python3
"""E11a: staves and systems of a page from the detector's masks alone.

No engine reading is used: the input is the page image and the detector's
class map (detector.predict).  Every staff and every system link
carries a confidence and the reasons for doubt.

Method
* Staff lines.  The staff mask is cut into vertical strips of ~3 staff
  spaces.  In each strip the row profile of the mask gives line positions
  (a tilt of 1 degree moves a line by 0.05 space inside a strip); five
  consecutive, equally spaced lines are a staff candidate.
* Tracks.  Candidates of neighbouring strips with the same centre (within
  0.35 space, up to 3 strips apart) form a track.  A track that shares
  lines with a longer one is dropped (a ledger line over a strip gives a
  five-line group shifted by one space, but only for a strip or two).
* Extent.  A track is extended strip by strip while at least 3 of its 5
  predicted lines are in the mask, then trimmed to the pixel columns where
  that holds.  The centre line is the smoothed sequence of the strips'
  measured centres (piecewise linear, so a bowed staff is followed); the
  line spacing is a linear fit over the staff.
* Confidence per staff: share of strips with all five lines, residual of
  the measured line positions against the model, spacing against the
  page's median, width, detector confidence on the lines.
* Systems.  Two vertically neighbouring staves belong to one system when a
  vertical stroke of the structure classes (system-start line, bar line,
  brace or bracket; stems as a weaker witness) fills the gap between them.

Output (JSON, one object per page):
  {"staff_space": px, "staves": [{"id", "x0", "x1", "cy", "space",
     "skew_deg", "bow_sp", "pts": [[x, centre_y, space], ...], "conf",
     "reasons": [...]}, ...],            # top to bottom
   "systems": [[staff ids], ...],
   "links": [{"upper", "lower", "connectors", "coverage", "conf",
              "joined", "reasons"}]}
Line i (0 = top ... 4 = bottom) of a staff at column x:
  centre_y(x) + (i - 2) * space(x), both interpolated over "pts".

Usage:
  staves_map.py [--model PATH] [--fine] [--out DIR] [--overlay] IMAGE...
  staves_map.py --eval [--model PATH] IMAGE...   IMAGE.staves.json (and
        .systems.json) of staves_classic.py beside each image are the reference
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

STAFF = 1
LEDGER = 17                       # labels v5
STRUCT_V4 = (10,)
STRUCT_V5 = (10, 26, 27, 28)      # other structure (brace), bar line kinds
STEM = 3
PROF_THR = 0.35                   # strip row profile: a line is present
LINK_DY = 0.35                    # spaces: same staff in the next strip
LINK_GAP = 3                      # strips a track may skip
JOIN_COVER = 0.75                 # gap coverage of a connecting stroke
CONF_REVIEW = 0.6                 # staves below this need a second look


def estimate_space(mask):
    """Staff space from the staff mask alone: the most frequent vertical
    distance between consecutive mask runs in sampled columns."""
    h, w = mask.shape
    gaps = []
    for x in range(0, w, max(1, w // 300)):
        ys = np.flatnonzero(mask[:, x])
        if len(ys) < 5:
            continue
        starts = ys[np.r_[True, np.diff(ys) > 1]]
        g = np.diff(starts)
        gaps.append(g[(g >= 5) & (g <= h // 6)])
    if not gaps:
        return None
    g = np.concatenate(gaps)
    if len(g) < 20:
        return None
    hist = np.convolve(np.bincount(g), [1, 2, 1], mode="same")
    return float(hist.argmax())


def strip_lines(prof, thr=PROF_THR):
    """Row profile of one strip -> [(centre y, peak strength), ...]."""
    rows = np.flatnonzero(prof >= thr)
    out = []
    if not len(rows):
        return out
    start = prev = rows[0]
    for y in list(rows[1:]) + [None]:
        if y is not None and y - prev <= 2:
            prev = y
            continue
        seg = prof[start:prev + 1]
        ys = np.arange(start, prev + 1)
        out.append((float((ys * seg).sum() / seg.sum()), float(seg.max())))
        if y is not None:
            start = prev = y
    return out


def strip_candidates(lines, sp):
    """Five consecutive, equally spaced lines -> (centre, spacing, dev)."""
    out = []
    ys = [l[0] for l in lines]
    for i in range(len(ys) - 4):
        g = np.diff(ys[i:i + 5])
        med = float(np.median(g))
        if not 0.6 * sp <= med <= 1.5 * sp:
            continue
        dev = float(np.abs(g - med).max())
        if dev > 0.2 * med + 1:
            continue
        out.append((float(np.mean(ys[i:i + 5])), med, dev))
    return out


class _Track:
    def __init__(self, k, c, d):
        self.k = [k]
        self.c = [c]
        self.d = [d]

    def predict(self, k):
        """Centre at strip k: linear through the nearest three points."""
        ks, cs = np.array(self.k, float), np.array(self.c, float)
        order = np.argsort(np.abs(ks - k))[:3]
        if len(order) < 2 or np.ptp(ks[order]) == 0:
            return float(cs[order[0]])
        a, b = np.polyfit(ks[order], cs[order], 1)
        # a neighbour's slope, but never more than 3 degrees of tilt
        return float(a * k + b)

    def space(self):
        return float(np.median(self.d))


def find_staves(mask, sp=None, conf_map=None):
    """Staves of a page from its staff mask (bool H x W).  conf_map: the
    detector's per-pixel confidence (uint8 0-255) or None."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    sp = sp or estimate_space(mask)
    if not sp:
        return [], None
    sw = max(16, int(round(3 * sp)))
    n = max(1, w // sw)
    edges = [round(i * w / n) for i in range(n + 1)]
    profs = [mask[:, edges[i]:edges[i + 1]].mean(1) for i in range(n)]
    lines = [strip_lines(p) for p in profs]
    cands = [strip_candidates(l, sp) for l in lines]

    # ---- tracks: link candidates left to right -------------------------
    tracks, open_ = [], []
    for k in range(n):
        used = set()
        open_ = [t for t in open_ if k - t.k[-1] <= LINK_GAP + 1]
        for t in sorted(open_, key=lambda t: -len(t.k)):
            best = None
            for j, (c, d, _dev) in enumerate(cands[k]):
                if j in used:
                    continue
                dy = abs(c - t.predict(k))
                if dy <= LINK_DY * sp * (1 + 0.5 * (k - t.k[-1] - 1)) and \
                        abs(d - t.space()) <= 0.15 * t.space() and \
                        (best is None or dy < best[0]):
                    best = (dy, j)
            if best:
                c, d, _dev = cands[k][best[1]]
                t.k.append(k)
                t.c.append(c)
                t.d.append(d)
                used.add(best[1])
        for j, (c, d, _dev) in enumerate(cands[k]):
            if j not in used:
                t = _Track(k, c, d)
                tracks.append(t)
                open_.append(t)
    # a track sharing lines with a longer one over the same columns is a
    # shifted reading of that staff (ledger line, lyric underline)
    tracks.sort(key=lambda t: -len(t.k))
    kept = []
    for t in tracks:
        clash = False
        for u in kept:
            if t.k[0] > u.k[-1] + 1 or t.k[-1] < u.k[0] - 1:
                continue
            km = (max(t.k[0], u.k[0]) + min(t.k[-1], u.k[-1])) / 2
            if abs(t.predict(km) - u.predict(km)) < 4.5 * u.space():
                clash = True
                break
        if not clash:
            kept.append(t)
    # two pieces of one staff (a wide gap under dense symbols): join
    kept.sort(key=lambda t: t.k[0])
    merged = []
    for t in kept:
        for u in merged:
            if t.k[0] > u.k[-1] and \
                    abs(t.c[0] - u.predict(t.k[0])) <= 0.5 * sp * (
                        1 + 0.1 * (t.k[0] - u.k[-1])) and \
                    abs(t.space() - u.space()) <= 0.12 * u.space():
                u.k += t.k
                u.c += t.c
                u.d += t.d
                break
        else:
            merged.append(t)
    page_d = float(np.median([t.space() for t in merged])) if merged else sp

    # ---- phase A: every track claims its strips -------------------------
    # longest first; a track stops where a longer one already holds the
    # same lines, so an incipit or a piece cut off by dense beams cannot
    # run along the whole staff a second time
    owned = [[] for _ in range(n)]          # strip -> [(centre, piece)]
    pieces = []
    for t in sorted(merged, key=lambda t: -len(t.k)):
        d = t.space()
        tol = max(1, int(round(0.25 * d)))

        def support(k, c):
            """(number of the 5 lines present, measured centre or None)."""
            p = profs[k]
            found = []
            for i in range(5):
                y = int(round(c + (i - 2) * d))
                lo, hi = max(0, y - tol), min(h, y + tol + 1)
                if lo >= hi:
                    continue
                seg = p[lo:hi]
                if seg.max() >= PROF_THR:
                    found.append(lo + int(seg.argmax()) - (i - 2) * d)
            return len(found), (float(np.median(found)) if found else None)

        def taken(k, c):
            # two staves are never closer than their own height
            return any(abs(c - oc) < 4.2 * d for oc, _p in owned[k])

        five = {k for k, c in zip(t.k, t.c) if not taken(k, c)}
        pts = {k: c for k, c in zip(t.k, t.c) if k in five}
        if not pts:
            continue
        # fill the inner gaps and extend both ways while >= 3 lines hold
        for k in range(min(pts), max(pts) + 1):
            if k not in pts:
                pred = t.predict(k)
                nl, c = support(k, pred)
                if nl >= 3 and not taken(k, pred):
                    pts[k] = c
        for step in (-1, 1):
            k = (min(pts) if step < 0 else max(pts)) + step
            miss = 0
            while 0 <= k < n and miss < 2:
                ks = sorted(pts)
                near = ks[:5] if step < 0 else ks[-5:]
                if len(near) >= 2:
                    a, b = np.polyfit(near, [pts[q] for q in near], 1)
                    a = float(np.clip(a, -0.05 * sw, 0.05 * sw))
                    ref = near[0] if step < 0 else near[-1]
                    pred = pts[ref] + a * (k - ref)
                else:
                    pred = pts[near[0]]
                if taken(k, pred):
                    break
                nl, c = support(k, pred)
                if nl >= 3 and abs(c - pred) <= 0.25 * d:
                    pts[k] = c
                    if nl == 5:
                        five.add(k)
                    miss = 0
                else:
                    miss += 1
                k += step
        piece = {"pts": pts, "five": five, "d": list(t.d), "kd": list(t.k),
                 "joined": 0}
        for k, c in pts.items():
            owned[k].append((c, len(pieces)))
        pieces.append(piece)
    # ---- pieces of one staff that meet end to end are one staff ---------
    pieces.sort(key=lambda p: min(p["pts"]))
    joined = []
    for p in pieces:
        k0 = min(p["pts"])
        for u in joined:
            k1 = max(u["pts"])
            du = float(np.median(u["d"]))
            if 0 < k0 - k1 <= 3 and \
                    abs(p["pts"][k0] - u["pts"][k1]) <= 0.5 * du and \
                    abs(float(np.median(p["d"])) - du) <= 0.12 * du:
                u["pts"].update(p["pts"])
                u["five"] |= p["five"]
                u["d"] += p["d"]
                u["kd"] += p["kd"]
                u["joined"] += 1
                break
        else:
            joined.append(p)

    staves = []
    for piece in joined:
        pts, five = piece["pts"], piece["five"]
        d = float(np.median(piece["d"]))
        tol = max(1, int(round(0.25 * d)))
        ks = sorted(pts)
        if len(ks) < 2:
            continue
        xs = np.array([(edges[k] + edges[k + 1]) / 2 for k in ks])
        cs = np.array([pts[k] for k in ks])
        # smooth: median of 3 against single-strip outliers
        cs_s = cs.copy()
        if len(cs) >= 3:
            cs_s[1:-1] = np.median(np.stack([cs[:-2], cs[1:-1], cs[2:]]), 0)
        lin = np.polyfit(xs, cs_s, 1)
        bow = float(np.abs(cs_s - np.polyval(lin, xs)).max() / d)
        # spacing: linear over the staff when enough five-line strips
        kd = np.array([(edges[k] + edges[k + 1]) / 2 for k in piece["kd"]])
        dd = np.array(piece["d"])
        if len(kd) >= 6 and np.ptp(kd) > 10 * d:
            sa, sb = np.polyfit(kd, dd, 1)
            ds = np.clip(sa * xs + sb, 0.9 * d, 1.1 * d)
        else:
            ds = np.full(len(xs), d)
        # pixel extent: columns of the end strips with >= 3 lines in the mask
        def col_ok(k, c, dk):
            x0_, x1_ = edges[k], edges[k + 1]
            rows = [int(round(c + (i - 2) * dk)) for i in range(5)]
            cnt = np.zeros(x1_ - x0_, int)
            for y in rows:
                lo, hi = max(0, y - tol), min(h, y + tol + 1)
                if lo < hi:
                    cnt += mask[lo:hi, x0_:x1_].any(0)
            return np.flatnonzero(cnt >= 3) + x0_
        left = col_ok(ks[0], cs_s[0], ds[0])
        right = col_ok(ks[-1], cs_s[-1], ds[-1])
        x0 = int(left.min()) if len(left) else edges[ks[0]]
        x1 = int(right.max()) if len(right) else edges[ks[-1] + 1] - 1
        # residual of every measured line against the model, in spaces
        res = []
        for k, c, dk in zip(ks, cs_s, ds):
            for y, _s in lines[k]:
                i = round((y - c) / dk)
                if -2 <= i <= 2:
                    res.append((y - c - i * dk) / dk)
        resid = float(np.sqrt(np.mean(np.square(res)))) if res else 1.0
        n_strips = ks[-1] - ks[0] + 1
        s5 = len([k for k in five if ks[0] <= k <= ks[-1]]) / n_strips
        width = (x1 - x0) / d
        ratio = d / page_d
        dc = None
        if conf_map is not None:
            vals = []
            for k, c, dk in zip(ks, cs_s, ds):
                for i in range(5):
                    y = int(round(c + (i - 2) * dk))
                    if 0 <= y < h:
                        seg = conf_map[y, edges[k]:edges[k + 1]]
                        m = mask[y, edges[k]:edges[k + 1]]
                        if m.any():
                            vals.append(seg[m].mean() / 255)
            dc = float(np.mean(vals)) if vals else None
        reasons = []
        conf = min(1.0, s5 / 0.8) ** 0.5
        if s5 < 0.6:
            reasons.append("gaps")
        conf *= float(np.exp(-(resid / 0.2) ** 2))
        if resid > 0.12:
            reasons.append("wobble")
        if not 0.8 <= ratio <= 1.25:
            conf *= 0.6
            reasons.append("spacing_odd")
        if width < 8:
            conf *= max(0.2, width / 8)
            reasons.append("short")
        if dc is not None and dc < 0.75:
            conf *= dc / 0.75
            reasons.append("lowconf")
        if bow > 0.5:
            reasons.append("bowed")           # followed, but worth a look
        if piece["joined"]:
            reasons.append("joined")          # pieces met end to end
        staves.append({
            "x0": x0, "x1": x1,
            "cy": round(float(np.interp((x0 + x1) / 2, xs, cs_s)), 1),
            "space": round(d, 2),
            "skew_deg": round(float(np.degrees(np.arctan(lin[0]))), 3),
            "bow_sp": round(bow, 2),
            "pts": [[int(round(x)), round(float(c), 1), round(float(dk), 2)]
                    for x, c, dk in zip(xs, cs_s, ds)],
            "five_line_share": round(s5, 2), "resid_sp": round(resid, 3),
            "det_conf": None if dc is None else round(dc, 3),
            "conf": round(float(conf), 3), "reasons": reasons})
    staves.sort(key=lambda s: (s["cy"], s["x0"]))
    for i, s in enumerate(staves):
        s["id"] = i
    return staves, sp


def line_y(staff, x, i=2):
    """y of line i (0 top .. 4 bottom; 2 = centre) of a staff at column x."""
    p = np.array(staff["pts"], float)
    return float(np.interp(x, p[:, 0], p[:, 1])
                 + (i - 2) * np.interp(x, p[:, 0], p[:, 2]))


def group_systems(staves, strong, weak=None, ink=None):
    """Systems from strokes that fill the gap between neighbouring staves.
    strong: mask of the structure classes (bar lines, system-start line,
    brace); weak: stems (some prints' long strokes come out as stems);
    ink: dark pixels of the page.  A column of ink that runs through the
    whole gap is a stroke whatever the detector called its parts (a long
    thin system line through lyrics is often classified in pieces): it
    counts as a connector when at least 30 % of it is structure or stem.
    Returns (systems, links)."""
    h, w = strong.shape
    ker = np.ones((1, 5), np.uint8)
    S = cv2.dilate(strong.astype(np.uint8), ker).astype(bool)
    W = cv2.dilate(weak.astype(np.uint8), ker).astype(bool) | S \
        if weak is not None else S
    INK = cv2.dilate(ink.astype(np.uint8), ker).astype(bool) \
        if ink is not None else None
    links = []
    order = sorted(range(len(staves)), key=lambda i: staves[i]["cy"])
    parent = {s["id"]: s["id"] for s in staves}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a in range(len(order)):
        u = staves[order[a]]
        # the nearest staff below that overlaps u in x
        low = None
        for b in range(a + 1, len(order)):
            v = staves[order[b]]
            if min(u["x1"], v["x1"]) - max(u["x0"], v["x0"]) > \
                    0.3 * min(u["x1"] - u["x0"], v["x1"] - v["x0"]) and \
                    v["cy"] - u["cy"] > 3 * u["space"]:
                low = v
                break
        if low is None:
            continue
        v = low
        xa = max(0, min(u["x0"], v["x0"]) - int(2 * u["space"]))
        xb = min(w - 1, max(u["x1"], v["x1"]) + int(2 * u["space"]))
        xs = np.arange(xa, xb + 1)
        pu, pv = np.array(u["pts"], float), np.array(v["pts"], float)
        top = np.interp(xs, pu[:, 0], pu[:, 1]) + \
            2.3 * np.interp(xs, pu[:, 0], pu[:, 2])
        bot = np.interp(xs, pv[:, 0], pv[:, 1]) - \
            2.3 * np.interp(xs, pv[:, 0], pv[:, 2])
        y0, y1 = int(max(0, top.min())), int(min(h, bot.max() + 1))
        if y1 - y0 < 2:
            continue
        rows = np.arange(y0, y1)[:, None]
        inside = (rows >= top[None, :]) & (rows <= bot[None, :])
        cnt = np.maximum(1, inside.sum(0))
        cov_s = (S[y0:y1, xa:xb + 1] & inside).sum(0) / cnt
        cov_w = (W[y0:y1, xa:xb + 1] & inside).sum(0) / cnt

        def runs(ok):
            return int((np.diff(np.r_[0, ok.astype(int)]) == 1).sum())
        ok_s, ok_w = cov_s >= JOIN_COVER, cov_w >= JOIN_COVER
        n_ink = 0
        if INK is not None:
            cov_i = (INK[y0:y1, xa:xb + 1] & inside).sum(0) / cnt
            through = cov_i >= 0.93
            n_ink = runs(through & (cov_w >= 0.3) & ~ok_s)
            ok_s = ok_s | (through & (cov_s >= 0.3))
            ok_w = ok_w | (through & (cov_w >= 0.3))
        ns, nw = runs(ok_s), runs(ok_w)
        best = float(max(cov_s.max(), cov_w.max()))
        reasons = []
        # one unbroken ink stroke through the whole gap joins even when the
        # detector calls it a stem (hand-drawn system lines): a note stem
        # does not reach from one staff to the next
        joined = ns >= 1 or nw >= 2 or n_ink >= 1
        if ns >= 2:
            conf = 0.98
        elif ns == 1:
            conf = 0.9
        elif nw >= 2:
            conf = 0.7
            reasons.append("stems_only")
        elif n_ink >= 1:
            conf = 0.7
        elif nw == 1:
            conf = 0.55            # one stem-like stroke: not joined
            reasons.append("single_weak_stroke")
        elif best >= 0.5:
            conf = 0.6             # a broken stroke: could be a system line
            reasons.append("partial_stroke")
        else:
            conf = 0.95
        if joined and n_ink and ns <= n_ink:
            reasons.append("by_ink_stroke")
            conf = min(conf, 0.8)
        links.append({"upper": u["id"], "lower": v["id"], "connectors": ns,
                      "weak_connectors": nw, "coverage": round(best, 2),
                      "joined": bool(joined), "conf": conf,
                      "reasons": reasons})
        if joined:
            parent[find(v["id"])] = find(u["id"])
    groups = {}
    for s in staves:
        groups.setdefault(find(s["id"]), []).append(s["id"])
    systems = sorted(groups.values(),
                     key=lambda g: min(staves[i]["cy"] for i in g))
    return systems, links


def read_page(gray, cls, conf_map=None, fine=None):
    """Staves and systems of one page.  cls: detector class map at gray's
    size (v4 view or the 32 v5 classes; fine=None decides by its values)."""
    from . import staffspace
    if fine is None:
        fine = bool((cls > 16).any())
    mask = cls == STAFF
    sp, _t = staffspace.estimate(gray)
    sp_m = estimate_space(mask)
    reasons = []
    if sp and sp_m and abs(sp - sp_m) > 0.2 * sp:
        reasons.append(f"staff_space_disagree:{sp:g}/{sp_m:g}")
    staves, sp_used = find_staves(mask, sp_m or sp, conf_map)
    strong = np.isin(cls, STRUCT_V5 if fine else STRUCT_V4)
    systems, links = group_systems(staves, strong, cls == STEM,
                                   gray < 150)
    # a ruled staff with nothing written on it (pre-ruled manuscript paper)
    sym = (cls != 0) & (cls != STAFF) & (cls != LEDGER)
    for s in staves:
        xs = np.arange(s["x0"], s["x1"] + 1)
        p = np.array(s["pts"], float)
        c = np.interp(xs, p[:, 0], p[:, 1])
        d = s["space"]
        rows = np.arange(-int(2.0 * d), int(2.0 * d) + 1)
        yy = np.clip((c[None, :] + rows[:, None]).round().astype(int), 0,
                     cls.shape[0] - 1)
        share = float(sym[yy, xs[None, :]].any(0).mean())
        heads = int(np.isin(cls[yy, xs[None, :]], (2, 16, 5)).sum())
        s["symbol_columns"] = round(share, 3)
        # bar lines and the system line may cross an unused staff
        s["empty"] = bool(share < 0.1 and heads < 0.5 * d * d)
    if fine:
        for s in staves:
            s["signature"] = read_signature(s, cls, conf_map)
    return {"staff_space": sp_used, "labels": "v5" if fine else "v4",
            "page_reasons": reasons, "staves": staves, "systems": systems,
            "links": links,
            "review": sorted({s["id"] for s in staves
                              if s["conf"] < CONF_REVIEW})}


# ---- clef, key and time signature at a staff start (labels v5) ---------
CLEF_CLASSES = {18: "G", 19: "F", 20: "C"}
SIG_REVIEW = 0.6


def _comps(mask, min_area):
    n, _lab, st, cen = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in st[k])
        if area >= min_area:
            out.append({"x": x, "y": y, "w": w, "h": h, "area": area,
                        "cx": float(cen[k][0]), "cy": float(cen[k][1])})
    return sorted(out, key=lambda c: c["x"])


def _strokes(mask, d):
    """Number of vertical strokes in a glyph mask: runs of columns holding
    a vertical ink run of at least 1.4 staff spaces (gaps of up to 3 px
    closed first: staff lines cut the strokes).  A sharp or natural has two
    such strokes, a flat one — also where old engravings set the glyphs of
    a key signature so close that they touch or overlap in x."""
    if not mask.any():
        return 0
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((5, 1), np.uint8))
    need = 1.4 * d
    run = np.zeros(m.shape[1], np.int32)
    best = np.zeros(m.shape[1], np.int32)
    for row in m:
        run = (run + 1) * row
        best = np.maximum(best, run)
    ok = (best >= need).astype(np.uint8)
    ok = cv2.morphologyEx(ok[None, :], cv2.MORPH_CLOSE,
                          np.ones((1, 3), np.uint8))[0]
    return int((np.diff(np.r_[0, ok]) == 1).sum())


def read_signature(staff, cls, conf_map=None, x_from=None):
    """Clef, key signature and time signature printed at the start of a
    staff, from a v5 class map (PIX_CLASSES_V5).  x_from: left edge of the
    search (default the staff's start); the search spans 16 staff spaces.

    Returns {"clef": {"sign", "line", "octave", "conf", "reasons"} or None,
             "key": {"fifths", "glyphs", "conf", "reasons"},
             "time": {"present", "kind", "conf", "reasons"},
             "x_end": first column after the signature}.
    The clef line is counted from the bottom line (MusicXML).  What the
    classes cannot tell is said, not guessed: the digits of a time
    signature are not read (kind 'numeric' / 'symbol' only)."""
    h, w = cls.shape
    d = staff["space"]
    xa = int(max(0, (staff["x0"] if x_from is None else x_from) - d))
    xb = int(min(w, xa + 17 * d))
    cy = line_y(staff, (xa + xb) / 2)
    ya, yb = int(max(0, cy - 6 * d)), int(min(h, cy + 6 * d))
    reg = cls[ya:yb, xa:xb]
    cm = conf_map[ya:yb, xa:xb] if conf_map is not None else None
    band = np.zeros(reg.shape, bool)
    b0, b1 = int(cy - 3.2 * d - ya), int(cy + 3.2 * d - ya)
    band[max(0, b0):b1] = True

    def mconf(mask):
        if cm is None or not mask.any():
            return 1.0
        return float(cm[mask].mean() / 255)

    out = {}
    # ---- clef: the leftmost clef ink in the staff band -----------------
    # clefs reach beyond the staff (G clef; a C clef on the bottom line)
    cband = np.zeros(reg.shape, bool)
    cband[max(0, int(cy - 4.3 * d - ya)):int(cy + 4.3 * d - ya)] = True
    cl = np.isin(reg, list(CLEF_CLASSES)) & cband
    comps = _comps(cv2.dilate(cl.astype(np.uint8), np.ones((5, 3), np.uint8)),
                   1.5 * d * d)
    # a clef glyph is wide (G 2.6 x 7 spaces, C 2.7 x 4, F 2.7 x 3) and
    # stands on the staff.  Not clefs: the heavy bar that opens a system
    # (tall and narrow; to the detector it looks like the bars of a C clef)
    # and stray clef-coloured bits beside the staff (brace ends)
    comps = [c for c in comps
             if c["w"] >= 0.9 * d and c["h"] <= 4.0 * c["w"]
             and c["y"] + ya < cy + 2.2 * d and c["y"] + c["h"] + ya > cy - 2.2 * d]
    clef_x1 = 0
    if comps:
        c0 = comps[0]
        sel = np.zeros(reg.shape, bool)
        sel[:, c0["x"]:c0["x"] + c0["w"]] = True
        sel &= cl
        area = {k: int((sel & (reg == k)).sum()) for k in CLEF_CLASSES}
        tot = sum(area.values())
        k = max(area, key=area.get)
        share = area[k] / max(1, tot)
        ys, _xs = np.nonzero(sel & (reg == k))
        yc = float(ys.mean()) + ya
        reasons = []
        conf = share * mconf(sel)
        if share < 0.8:
            reasons.append("clef_kind_amb")
        sign, line, octave = CLEF_CLASSES[k], None, 0
        if sign == "G":
            line = 2
        elif sign == "F":
            line = 4
        else:
            # the C clef is symmetric about the line it names
            pos = (yc - cy) / d              # spaces below the middle line
            line = int(round(3 - pos))
            off = abs((3 - pos) - line)
            if off > 0.3:
                reasons.append("clef_line_amb")
                conf *= 0.7
            if not 1 <= line <= 5:
                reasons.append("clef_line_odd")
                conf *= 0.5
        eight = (reg == 21)
        eight[:, :max(0, c0["x"] - int(d))] = False
        eight[:, c0["x"] + c0["w"] + int(d):] = False
        n8 = int(eight.sum())
        if n8 >= 0.12 * d * d:
            e_y = float(np.nonzero(eight)[0].mean()) + ya
            octave = -1 if e_y > cy else 1
        elif n8 >= 0.04 * d * d:
            reasons.append("octave_amb")
            conf *= 0.8
        clef_x1 = c0["x"] + c0["w"]
        # further clefs in the span: an incipit in old clefs before the
        # modern clef, or a clef change -- said, not resolved here
        later = []
        for c in comps[1:]:
            sub = reg[:, c["x"]:c["x"] + c["w"]]
            ar = {k: int(((sub == k) & cband[:, c["x"]:c["x"] + c["w"]]).sum())
                  for k in CLEF_CLASSES}
            later.append({"sign": CLEF_CLASSES[max(ar, key=ar.get)],
                          "x": xa + c["x"]})
        if later:
            reasons.append("several_clefs")
        out["clef"] = {"sign": sign, "line": line, "octave": octave,
                       "x": xa + c0["x"], "conf": round(conf, 3),
                       "later": later, "reasons": reasons}
    else:
        out["clef"] = None
    # ---- key signature: key-accidental glyphs right of the clef --------
    first_note = np.isin(reg, (2, 16)) & band
    cols = np.flatnonzero(first_note[:, clef_x1:].sum(0) >= 0.3 * d)
    x_note = clef_x1 + int(cols[0]) if len(cols) else reg.shape[1]
    keym = np.isin(reg, (23, 24, 25)) & band
    keym[:, :clef_x1] = False
    keym[:, x_note:] = False
    # glyphs: components whose columns overlap are pieces of one glyph (a
    # staff line may cut it); neighbouring key accidentals stand side by
    # side.  No dilation: adjacent sharps touch after any vertical closing.
    glyphs = []
    for c in _comps(keym, 0.08 * d * d):
        g = glyphs[-1] if glyphs else None
        if g and min(g["x"] + g["w"], c["x"] + c["w"]) - max(g["x"], c["x"]) \
                >= 0.5 * min(g["w"], c["w"]):
            x1 = max(g["x"] + g["w"], c["x"] + c["w"])
            y1 = max(g["y"] + g["h"], c["y"] + c["h"])
            g["x"], g["y"] = min(g["x"], c["x"]), min(g["y"], c["y"])
            g["w"], g["h"] = x1 - g["x"], y1 - g["y"]
            g["area"] += c["area"]
        else:
            glyphs.append(dict(c))
    glyphs = [g for g in glyphs if g["area"] >= 0.25 * d * d]
    # only the run that starts next to the clef (a later key change or an
    # accidental misread as key ink is not this signature)
    run = []
    for g in glyphs:
        if run and g["x"] - (run[-1]["x"] + run[-1]["w"]) > 1.2 * d:
            break
        if not run and comps and g["x"] - clef_x1 > 4.5 * d:
            break
        run.append(g)
    reasons = []
    kinds = {23: 0, 24: 0, 25: 0}
    key_x1 = clef_x1
    for g in run:
        sub = reg[:, g["x"]:g["x"] + g["w"]]
        cnt = {k: int((sub == k).sum()) for k in kinds}
        kinds[max(cnt, key=cnt.get)] += 1
        key_x1 = max(key_x1, g["x"] + g["w"])
    n_sh, n_fl, n_nat = kinds[23], kinds[24], kinds[25]
    conf = 1.0
    if run:
        sel = np.zeros(reg.shape, bool)
        for g in run:
            sel[g["y"]:g["y"] + g["h"], g["x"]:g["x"] + g["w"]] = True
        conf = mconf(sel & keym)
        # the count: vertical strokes (two per sharp or natural, one per
        # flat); the glyph groups above are the cross-check where glyphs
        # stand apart, and the only count where no stroke is long enough
        st_sh = _strokes(sel & (reg == 23), d)
        st_fl = _strokes(sel & (reg == 24), d)
        st_nat = _strokes(sel & (reg == 25), d)
        by_stroke = {23: (st_sh + 1) // 2, 24: st_fl, 25: (st_nat + 1) // 2}
        if st_sh % 2 or st_nat % 2:
            reasons.append("key_count_amb")  # half a sharp
            conf *= 0.6
        for k, n_glyph in ((23, n_sh), (24, n_fl), (25, n_nat)):
            if by_stroke[k] < n_glyph:
                # fewer strokes than separate glyphs: strokes too short
                # or broken; keep the glyph count, say so
                if "key_count_amb" not in reasons:
                    reasons.append("key_count_amb")
                    conf *= 0.6
                by_stroke[k] = n_glyph
        n_sh, n_fl, n_nat = by_stroke[23], by_stroke[24], by_stroke[25]
        span = (run[-1]["x"] + run[-1]["w"] - run[0]["x"]) / d
        n_all = max(1, n_sh + n_fl + n_nat)
        if not 0.45 <= span / n_all <= 1.7 and \
                "key_count_amb" not in reasons:
            reasons.append("key_count_amb")  # glyph pitch out of range
            conf *= 0.6
    if n_sh and n_fl:
        reasons.append("key_mixed")
        conf *= 0.5
    fifths = n_sh if n_sh >= n_fl else -n_fl
    if abs(fifths) > 7:
        reasons.append("key_too_many")
        conf *= 0.3
    out["key"] = {"fifths": int(fifths), "glyphs": len(run),
                  "strokes": [st_sh, st_fl, st_nat] if run else [0, 0, 0],
                  "naturals": int(n_nat), "conf": round(conf, 3),
                  "reasons": reasons}
    # ---- time signature ------------------------------------------------
    tm = (reg == 22) & band
    tm[:, :key_x1] = False
    tm[:, x_note:] = False
    tc = _comps(tm, 0.3 * d * d)
    tc = [c for c in tc if c["x"] - key_x1 < 5 * d]
    if tc:
        sel = np.zeros(reg.shape, bool)
        for c in tc:
            sel[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] = True
        up = [c for c in tc if c["cy"] + ya < cy - 0.4 * d]
        dn = [c for c in tc if c["cy"] + ya > cy + 0.4 * d]
        kind = "numeric" if up and dn else "symbol"
        out["time"] = {"present": True, "kind": kind,
                       "x": xa + min(c["x"] for c in tc),
                       "conf": round(mconf(sel & tm), 3),
                       "reasons": ["time_digits_unread"]}
        key_x1 = max(key_x1, max(c["x"] + c["w"] for c in tc))
    else:
        out["time"] = {"present": False, "kind": None, "conf": 1.0,
                       "reasons": []}
    out["x_end"] = xa + key_x1
    out["review"] = bool(
        (out["clef"] is None) or out["clef"]["conf"] < SIG_REVIEW
        or out["key"]["conf"] < SIG_REVIEW)
    return out


def overlay(gray, res):
    ov = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cols = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255),
            (200, 0, 200), (160, 160, 0)]
    sys_of = {i: k for k, g in enumerate(res["systems"]) for i in g}
    for s in res["staves"]:
        col = cols[sys_of[s["id"]] % len(cols)]
        p = np.array(s["pts"], float)
        xs = np.r_[s["x0"], p[:, 0][(p[:, 0] > s["x0"]) & (p[:, 0] < s["x1"])],
                   s["x1"]]
        for i in (0, 4):
            pts = np.array([[x, line_y(s, x, i)] for x in xs], np.int32)
            cv2.polylines(ov, [pts], False, col, 2)
        cv2.line(ov, (s["x0"], int(line_y(s, s["x0"], 0))),
                 (s["x0"], int(line_y(s, s["x0"], 4))), col, 2)
        cv2.line(ov, (s["x1"], int(line_y(s, s["x1"], 0))),
                 (s["x1"], int(line_y(s, s["x1"], 4))), col, 2)
        sig = s.get("signature")
        txt = ""
        if sig:
            c = sig["clef"]
            txt = " " + (f"{c['sign']}{c['line']}"
                         + ("_8" if c["octave"] < 0 else "") if c else "?") \
                + f" k{sig['key']['fifths']:+d}" \
                + (" T" if sig["time"]["present"] else "")
        cv2.putText(ov, f"{s['id']} sys{sys_of[s['id']]} {s['conf']:.2f} "
                    + ",".join(s["reasons"]) + txt,
                    (s["x0"] + 10, int(line_y(s, s["x0"], 0)) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    return ov


def compare(res, ref_staves, ref_systems=None):
    """Found staves against staves_classic.py's [[cx, cy, w, h, ok], ...]."""
    out = {"ref": len(ref_staves), "found": 0, "missed": [], "spurious": [],
           "dcy": [], "dx0": [], "dx1": []}
    used = {}
    for j, (cx, cy, wd, ht, *_r) in enumerate(ref_staves):
        best = None
        for s in res["staves"]:
            if s["id"] in used.values():
                continue
            if not s["x0"] - wd / 4 <= cx <= s["x1"] + wd / 4:
                continue
            dy = abs(line_y(s, cx) - cy)
            if dy <= ht / 4 and (best is None or dy < best[0]):
                best = (dy, s)
        if best is None:
            out["missed"].append(j)
            continue
        s = best[1]
        used[j] = s["id"]
        out["found"] += 1
        out["dcy"].append(round(best[0], 1))
        out["dx0"].append(round(s["x0"] - (cx - wd / 2), 1))
        out["dx1"].append(round(s["x1"] - (cx + wd / 2), 1))
    out["spurious"] = [s["id"] for s in res["staves"]
                       if s["id"] not in used.values()]
    out["spurious_conf"] = [res["staves"][i]["conf"] for i in out["spurious"]]
    if ref_systems is not None:
        mine = {frozenset(g) for g in res["systems"]}
        want = [frozenset(used[j] for j in g if j in used)
                for g in ref_systems]
        out["systems_ref"] = len(want)
        out["systems_equal"] = sum(1 for g in want if g and g in mine)
    return out


def sig_eval(results, out=None):
    """Clef and key read at each staff start of homr's staff stacks
    (work[/mvt/N]/omr/homr/EDITION/VOICE-NN.png) against what the edition
    prints: clef from voices.NBA_CLEF / BGA_CLEF (nba; bga, bga2), key from
    movements.json.  Editions without a clef table are only tallied.
    results: [(path, read_page result)]."""
    import re
    from collections import Counter, defaultdict
    from . import paths
    paths.project_modules()
    import voices
    mv = json.load(open(paths.project_file("movements.json")))
    table = {"nba": voices.NBA_CLEF, "bga": voices.BGA_CLEF,
             "bga2": voices.BGA_CLEF}
    S = defaultdict(Counter)
    seen = defaultdict(Counter)
    wrong = []
    for path, res in results:
        parts = os.path.abspath(path).split(os.sep)
        ed, voice = parts[-2], os.path.basename(path)[0]
        m = re.search(r"/mvt/(\d+)/", path)
        nr = m.group(1) if m else "1"
        want_key = mv[nr].get("key")
        want_clef = table.get(ed, {}).get(voice)
        s = S[ed]
        for st in res["staves"]:
            sig = st.get("signature")
            if not sig:
                continue
            s["staves"] += 1
            c = sig["clef"]
            got = f"{c['sign']}{c['line']}" if c else None
            seen[ed][(voice, got, c["octave"] if c else 0)] += 1
            rev = sig["review"] or st["conf"] < CONF_REVIEW
            s["review"] += rev
            bad = []
            if want_clef is not None and got is None:
                s["clef_none"] += 1          # no clef in this image
            elif want_clef is not None:
                s["clef_n"] += 1
                if got == want_clef:
                    s["clef_ok"] += 1
                elif any(l["sign"] == want_clef[0] for l in c["later"]):
                    s["clef_later"] += 1     # incipit first, then this clef
                    bad.append(f"clef {got} first, {want_clef[0]} later")
                else:
                    bad.append(f"clef {got} != {want_clef}")
            if want_key is not None:
                s["key_n"] += 1
                if sig["key"]["fifths"] == want_key:
                    s["key_ok"] += 1
                else:
                    bad.append(f"key {sig['key']['fifths']} != {want_key}")
            if bad:
                s["bad"] += 1
                s["bad_review"] += rev
                wrong.append(f"{ed} {nr} {os.path.basename(path)} staff "
                             f"{st['id']}: " + ", ".join(bad)
                             + (" [review]" if rev else "")
                             + f" {(c or {}).get('reasons', [])}"
                             f"{sig['key']['reasons']}")
    lines = ["| edition | staves | no clef in image | clef right | right "
             "clef after another | key right | marked for "
             "review | wrong (any) | wrong and marked |", "|---" * 9 + "|"]
    tot = Counter()
    for ed in sorted(S):
        tot.update(S[ed])
    for ed, s in list(sorted(S.items())) + [("ALL", tot)]:
        frac = lambda a, b: f"{s[a]}/{s[b]}" if s[b] else "–"
        lines.append(f"| {ed} | {s['staves']} | {s['clef_none']} | "
                     f"{frac('clef_ok', 'clef_n')} | {s['clef_later']} "
                     f"| {frac('key_ok', 'key_n')} | {s['review']} | "
                     f"{s['bad']} | {s['bad_review']} |")
    lines += ["", "Clefs read per edition and voice (sign+line, octave):"]
    for ed in sorted(seen):
        lines.append(f"- {ed}: " + ", ".join(
            f"{v} {g}{'_8' if o < 0 else ''} x{n}"
            for (v, g, o), n in sorted(seen[ed].items(), key=str)))
    lines += ["", "Wrong readings:"] + [f"- {w}" for w in wrong[:80]]
    text = "\n".join(lines)
    print(text)
    if out:
        with open(os.path.join(out, "signature_report.md"), "w") as f:
            f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig-eval", action="store_true",
                    help="IMAGES are homr staff stacks: score clef and key "
                         "read at every staff start (needs --fine)")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fine", action="store_true",
                    help="labels-v5 model: use its own classes (ledger "
                         "lines apart from staff lines, bar line classes)")
    ap.add_argument("--out", default=None, help="directory for the results")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--cache", default=None,
                    help="directory to keep/reuse the class and confidence "
                         "maps (NAME.cls.png, NAME.conf.png)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from .detector import DEFAULT_MODEL, load_model, predict
    model = None
    tot = {"ref": 0, "found": 0, "missed": 0, "spurious": 0,
           "systems_ref": 0, "systems_equal": 0, "dcy": [], "dx0": [],
           "dx1": [], "low_conf": 0, "staves": 0}
    sig_results = []
    for path in a.images:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{path}: unreadable")
            continue
        tag = "__".join(os.path.abspath(path)[:-4].split(os.sep)[-5:])
        cls = cm = None
        if a.cache:
            cp = os.path.join(a.cache, tag + ".cls.png")
            if os.path.exists(cp):
                cls = cv2.imread(cp, cv2.IMREAD_GRAYSCALE)
                cm = cv2.imread(cp[:-8] + ".conf.png", cv2.IMREAD_GRAYSCALE)
        if cls is None:
            if model is None:
                from . import paths
                model = load_model(paths.models(a.model or DEFAULT_MODEL), fine=a.fine)
            cls, cm = predict(model, gray, norm=True, conf=True)
            if a.cache:
                os.makedirs(a.cache, exist_ok=True)
                cv2.imwrite(os.path.join(a.cache, tag + ".cls.png"), cls)
                cv2.imwrite(os.path.join(a.cache, tag + ".conf.png"), cm)
        res = read_page(gray, cls, cm, fine=a.fine or None)
        res["image"] = os.path.basename(path)
        sig_results.append((path, res))
        odir = a.out or os.path.dirname(path)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
        stem = os.path.join(odir, tag if a.out else
                            os.path.basename(path)[:-4])
        if not a.eval or a.out:
            with open(stem + ".e11staves.json", "w") as f:
                json.dump(res, f, indent=1, sort_keys=True)
                f.write("\n")
        if a.overlay:
            cv2.imwrite(stem + ".e11staves.jpg", overlay(gray, res),
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        line = (f"{path}: {len(res['staves'])} staves in "
                f"{len(res['systems'])} systems, space "
                f"{res['staff_space']}, review {res['review']}")
        if a.eval:
            rp = path[:-4] + ".staves.json"
            if not os.path.exists(rp):
                print(line + " (no reference)")
                continue
            ref = json.load(open(rp))
            sp_ = path[:-4] + ".systems.json"
            rsys = json.load(open(sp_)) if os.path.exists(sp_) else None
            c = compare(res, ref, rsys)
            for k in ("ref", "found"):
                tot[k] += c[k]
            tot["missed"] += len(c["missed"])
            tot["spurious"] += len(c["spurious"])
            for k in ("dcy", "dx0", "dx1"):
                tot[k] += c[k]
            tot["systems_ref"] += c.get("systems_ref", 0)
            tot["systems_equal"] += c.get("systems_equal", 0)
            tot["staves"] += len(res["staves"])
            tot["low_conf"] += len(res["review"])
            line += (f" | ref {c['ref']} found {c['found']} missed "
                     f"{c['missed']} spurious {c['spurious']}"
                     f"{c['spurious_conf']} systems "
                     f"{c.get('systems_equal')}/{c.get('systems_ref')}")
        print(line, flush=True)
    if a.sig_eval:
        sig_eval(sig_results, a.out)
    if a.eval and tot["ref"]:
        med = lambda v: round(float(np.median(np.abs(v))), 1) if v else None
        p95 = lambda v: round(float(np.percentile(np.abs(v), 95)), 1) \
            if v else None
        print(f"TOTAL staves ref {tot['ref']} found {tot['found']} missed "
              f"{tot['missed']} spurious {tot['spurious']}; systems equal "
              f"{tot['systems_equal']}/{tot['systems_ref']}; |dcy| median "
              f"{med(tot['dcy'])} p95 {p95(tot['dcy'])} px; |dx0| median "
              f"{med(tot['dx0'])} p95 {p95(tot['dx0'])}; |dx1| median "
              f"{med(tot['dx1'])} p95 {p95(tot['dx1'])}; staves below conf "
              f"{CONF_REVIEW}: {tot['low_conf']}/{tot['staves']}")


if __name__ == "__main__":
    main()
