#!/usr/bin/env python3
"""E11d pixel ledger ("unexplained ink"): account for the detector's ink in every bar
of a reading.

For every bar of the reading (the checker's manifest, omrpipe out/manifest.json), the
detector's connected components of the music classes inside the bar are put against
the notes the reading has there, and what no note, rest or mark of the reading claims is
reported as a sign of the bar:

  ink.head_unclaimed     a notehead (not a small grace/cue head, not in a word) no note of the reading
                         claims (head columns aligned in order, as the checker does)
  ink.hollow_mismatch    a head read filled that is hollow or the reverse, or a hollow
                         head with / without a stem read as whole / half the other way
  ink.breve_mismatch     a hollow head with a breve's side strokes read shorter than a
                         breve, or a breve read on a head without them
  ink.flag_mismatch      flag / beam levels at the stem end (checker's head_duration)
                         that do not give the reading's (printed) value of a filled head
  ink.dot_unclaimed      an augmentation dot right of a head column whose notes the
                         reading has undotted
  ink.dot_missing        a column the reading has dotted with no dot right of it
  ink.acc_unclaimed      an accidental before a claimed head whose kind contradicts the
                         note's alteration (a sharp before a note read natural, ...)
  ink.rest_unclaimed     a rest the reading has none for (rests aligned in order)
  ink.fermata_unclaimed  a fermata-shaped script the reading lacks (needs --marks)
  ink.unexplained        at least UNEXPLAINED_SP2 sp² of ink in the bar that nothing
                         claims: ink the net calls paper (thin halos opened away) plus
                         the components above that no note claims
  ink.unsure             at least UNSURE_SHARE of the bar's symbol pixels with a
                         winning-class probability below UNSURE_P

Every sign carries its count, the mean detector confidence of the components behind it
and their positions (review), so the decision states how sure it is. Bars on one staff
over the same x range (two parts on one staff) are accounted together: a per-note sign
goes to the note's bar, a sign of unclaimed ink to every bar of the staff there.

Detector: labels-v5 (32 classes, default v9gen2, the reader's) or a later model whose
checkpoint names its classes; a class named "noise" (scan noise, stains, show-through)
counts as explained ink and is reported apart ("noise_sp2"). Opt-in --noise-model: a
separate detector with a "noise" class (t9, 3 Dec 2026) is run only for P(noise); ink
pixels with P >= --noise-p (0.9) are known noise: explained (out of ink.unexplained and
ink.unsure, into noise_sp2); the class maps and every component sign stay --det's. Page
statistics then count the dots that are mostly noise (t9 calls hand-drawn dots noise).
Class, confidence and noise maps are cached by image and model hash (--cache).

Usage: ink_ledger.py --manifest out/manifest.json --out out/ink.json
           [--det PATH] [--threads 4] [--cache DIR] [--marks FILE]
           [--noise-model PATH [--noise-p 0.9]] [FILE...]
--marks: {"P<part>/b<bar>": {"fermata": n}} of the reading (omrpipe ledger_ink writes it
from score.musicxml); without it fermatas are not accounted (not_checked says so).
Output (deterministic, sorted keys): {"version": 1, "det": name, "det_sha256": ...,
 "constants": {...}, "bars": {bar id: {"checked": bool, "signs": {name: {"n", "conf",
 "pos"}}, "unexplained_sp2", "unexplained_share", "unsure_share", "noise_sp2",
 "not_checked": [...]}}, "pages": [{"image", "staff_space", "bars", "groups"}]}
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

VERSION = 1
DEFAULT_DET = "synth/model/unet_det_N_v9gen2.pt"     # relative to WORK
LEDGER_FROM = 2.75      # sp from the middle line: an unclaimed head farther out needs a
                        # ledger line to count (letters of words above the staff)
TEXT_NEAR = 0.3         # text / dynamic pixels around a head (of its area): a letter
SMALL_HEAD = 0.45       # of the page's median head area: a grace / cue head
DOT_BIG = 0.09          # sp²: augmentation dot (checker DOT_MIN_AREA)
DOT_HEAD_MAX = 0.3      # sp²: a head component no larger than this, round, is a dot
DOT_DX = 1.75           # sp right of the head's right edge (checker DOT_DX)
REST_DY = 3.0           # sp from the middle line: a rest inside the staff (lyric dashes
                        # below it come out as `rest`)
REST_MIN = 0.2          # sp²: rest component
SCRIPT_MIN = 0.2        # sp²: script component
FERMATA_W = 1.3         # sp: a script component at least this wide and
FERMATA_ASPECT = 1.2    # this much wider than tall is fermata-shaped
ACC_MIN = 0.1           # sp²: accidental component
PAPER_OPEN = 0.15       # sp: opening of the ink the net calls paper (halos away)
PAPER_MIN = 0.25        # sp²: smallest blob of such ink counted
NOISE_P = 0.9           # --noise-model: P(noise) from which an ink pixel is known noise
UNSURE_P = 0.6          # winning-class probability below this: an unsure pixel
# thresholds set by hand before any label was looked at; on the 2,958 bars of the
# evaluation sets pooled (Ricordi, BWV held-out, bench; 2 Dec 2026, work/ink) they fire
# on 0.7 % (unexplained; 95th percentile 0.73 sp²) and 2.6 % (unsure; p95 0.093)
UNEXPLAINED_SP2 = 3.0
UNSURE_SHARE = 0.12
CONF_MIN = 0.75         # a per-head attribute sign needs a head this sure (checker's)

# classes by name (labels v5); everything else of the model counts as explained
HEADS = ("notehead", "notehead_hollow")
ACCS = {"acc_sharp": 1, "acc_flat": -1, "acc_natural": 0, "accidental": None}
BARLINES = ("structure", "barline", "barline_double", "barline_repeat")
NOT_SYMBOL = ("paper", "staff", "ledger")
V5 = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_det(path):
    """A detector checkpoint with its own class names (32 = labels v5, more = later
    models, e.g. with a "noise" class), or an .onnx export of a labels-v5 model."""
    import torch
    from .detector import load_model
    from .detector_train import PIX_CLASSES_V5, UNet
    if path.endswith(".onnx"):
        return load_model(path, fine=True), list(PIX_CLASSES_V5)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    names = list(ck.get("classes", PIX_CLASSES_V5))
    if names[:32] != list(PIX_CLASSES_V5):
        raise ValueError(f"{path}: not a labels-v5 model (classes {names[:5]}...)")
    m = UNet(cout=len(names), ch=ck.get("ch", 16), depth=ck.get("depth", 3),
             norm=ck.get("norm", False))
    m.load_state_dict(ck["state"])
    return m.eval(), names


def base_value(du):
    """(printed base value in quarters, dots) of a sounding duration, or None (tuplets
    are printed at the next binary value, as the checker's printed_dur)."""
    from .check import printed_dur
    d = printed_dur(Fraction(du))
    for dots, f in ((0, Fraction(1)), (1, Fraction(3, 2)), (2, Fraction(7, 4))):
        b = d / f
        if b > 0 and (b.numerator & (b.numerator - 1)) == 0 and \
                (b.denominator & (b.denominator - 1)) == 0 and b <= 8:
            return b, dots
    return None


def breve_sides(ink, staff, stemm, x, y, w, h, cy, sp):
    """A breve: short vertical strokes at both sides of a hollow head (the net labels
    them stem or accidental, and they are part of the head component). Ink in a strip
    at each side edge of the component 0.45-0.9 sp above and below its centre (where
    a whole note's oval has narrowed to nothing; staff rows left out) on at least half
    the rows, and none 2.2-2.8 sp away in the stem class (a stem would go on)."""
    H, W = ink.shape

    def strip(x0, x1):
        x0, x1 = int(max(0, x0)), int(min(W, x1))
        if x1 <= x0:
            return False
        rows = [r for r in list(range(int(cy - 0.9 * sp), int(cy - 0.45 * sp))) +
                list(range(int(cy + 0.45 * sp) + 1, int(cy + 0.9 * sp) + 1))
                if 0 <= r < H and not staff[r, x0:x1].any()]
        if len(rows) < 2:
            return False
        got = np.mean([ink[r, x0:x1].any() for r in rows])
        stem = False
        for lo, hi in ((cy - 2.8 * sp, cy - 2.2 * sp), (cy + 2.2 * sp, cy + 2.8 * sp)):
            rr = [r for r in range(int(lo), int(hi) + 1) if 0 <= r < H]
            if rr and np.mean([stemm[r, x0:x1].any() for r in rr]) >= 0.5:
                stem = True
        return got >= 0.5 and not stem
    return strip(x - 0.1 * sp, x + 0.35 * sp) and strip(x + w - 0.35 * sp, x + w + 0.1 * sp)


def undot(d):
    """A detector duration without its augmentation dot (x1.5)."""
    f = Fraction(d).limit_denominator(64)
    return float(f) if (f.numerator & (f.numerator - 1)) == 0 else float(f / Fraction(3, 2))


def put(signs, name, conf, x, y, n=1):
    s = signs.setdefault(name, {"n": 0, "cs": [], "pos": []})
    s["n"] += n
    s["cs"].append(float(conf))
    s["pos"].append([int(round(x)), int(round(y))])


def comps(mask, min_px):
    import cv2
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = [i for i in range(1, n) if st[i, 4] >= min_px]
    return lab, keep, st, cen


def page_ledger(gray, bars, model, names, marks, cache_file=None, noise_fn=None, noise_p=NOISE_P):
    """{bar id: result}, page statistics for the bars of ONE page image.
    noise_fn(flat page) -> P(noise) per pixel (uint8 0-255) of a separate noise model
    (opt-in): ink pixels at or above noise_p are known noise, i.e. explained ink."""
    import cv2
    from . import staffspace
    from . import check as C
    from .check_real import align_shift
    from .detector import predict
    from .detector_train import V5_TO_V4
    out = {}

    def unchecked(why):
        return {"checked": False, "signs": {}, "not_checked": [why]}
    sp, _t = staffspace.estimate(gray)
    if not sp:
        return {b["id"]: unchecked("all: no staff lines found on the page") for b in bars}, \
            {"staff_space": None}
    flat = C.flatten(gray, sp)
    sp = float(staffspace.estimate(flat)[0] or sp)
    pred = cm = None
    if cache_file and os.path.exists(cache_file):
        z = np.load(cache_file)
        pred, cm = z["cls"], z["conf"]
    if pred is None:
        pred, cm = predict(model, flat, norm=True, conf=True)
        if cache_file:
            np.savez_compressed(cache_file, cls=pred, conf=cm)
    ink = flat < 200
    cid = {n: i for i, n in enumerate(names)}
    lut = np.zeros(max(256, len(names)), np.uint8)
    for i, n in enumerate(names):
        lut[i] = V5_TO_V4[i] if i < len(V5_TO_V4) else 0     # "noise" etc. -> paper
    v4 = lut[pred]
    P = C.page_masks(v4, ink, sp, cm)
    hc_, hcomp, hparts = C.split_heads(P, sp)
    area = P["head_st"][:, 4] if len(P["head_st"]) else np.zeros(0)
    med = float(np.median(area)) if len(area) else 0.0
    small = area < SMALL_HEAD * med
    # a "head" in a word (dolce, lyrics) or a dynamic: letters the net took for heads
    textm = np.isin(pred, [cid[n] for n in ("text", "dynamic") if n in cid]) & ink
    for i_, (x, y, w, h, a_) in enumerate(P["head_st"]):
        e = int(round(0.5 * sp))
        if textm[max(0, y - e):y + h + e, max(0, x - e):x + w + e].sum() > TEXT_NEAR * a_:
            small[i_] = True
    cls_is = lambda *ns: np.isin(pred, [cid[n] for n in ns if n in cid])
    # barlines (v5 kinds and other structure), staff mask
    bls = []
    lab, keep, st, cen = comps(cls_is(*BARLINES) & ink, 1)
    for i in keep:
        x, y, w, h, _a = st[i]
        if h >= 3.5 * sp and w <= 0.8 * sp:
            bls.append((cen[i][0], y, y + h))
    staff = (cls_is("staff") & ink).astype(np.uint8)
    stemm = cls_is("stem") & ink
    ledgm = cls_is("ledger") & ink
    hgt, wid = gray.shape
    # bar boxes as the checker draws them
    allpos = [(d["x"], d["y"], k) for k, b in enumerate(bars) for d in b["notes"]
              if not d["rest"] and d["x"] is not None and 0 <= d["x"] < wid and 0 <= d["y"] < hgt]
    boxes = {}
    for k, b in enumerate(bars):
        notes = [d for d in b["notes"] if d["x"] is not None and 0 <= d["x"] < wid
                 and 0 <= d["y"] < hgt]
        pit = [d for d in notes if not d["rest"]]
        anchors = pit or notes
        if not anchors:
            out[b["id"]] = unchecked("all: no note or rest position in the bar")
            continue
        xs = [d["x"] for d in anchors]
        lo, hi = min(xs), max(xs)
        ymed = float(np.median([d["y"] for d in anchors]))
        lines = C.staff_lines(staff, lo - 3 * sp, hi + 3 * sp, ymed, sp)
        ymid = float(lines[2]) if lines else ymed
        row = [bl[0] for bl in bls if bl[1] - 1.5 * sp <= ymid <= bl[2] + 1.5 * sp]
        left = [x for x in row if lo - 12 * sp < x < lo - 0.3 * sp]
        right = [x for x in row if hi + 0.3 * sp < x < hi + 12 * sp]
        oth = [x for x, y, k2 in allpos if k2 != k and abs(y - ymid) <= 5 * sp]
        ol = [x for x in oth if x < lo]
        orr = [x for x in oth if x > hi]
        bx0 = max(left) if left else lo - min(8 * sp, max(3 * sp, lo - max(ol) - sp)) \
            if ol else lo - 3 * sp
        bx1 = min(right) if right else hi + min(8 * sp, max(3 * sp, min(orr) - hi - sp)) \
            if orr else hi + 3 * sp
        y0 = lines[0] - 3.5 * sp if lines else ymed - 4.5 * sp
        y1 = lines[4] + 3.5 * sp if lines else ymed + 4.5 * sp
        if pit:
            y0 = min(y0, min(d["y"] for d in pit) - sp)
            y1 = max(y1, max(d["y"] for d in pit) + sp)
        boxes[k] = [bx0, bx1, y0, y1, ymid, notes]
    # bars of one staff over the same x range: one group (union-find)
    par = {k: k for k in boxes}

    def root(k):
        while par[k] != k:
            k = par[k]
        return k
    ks = sorted(boxes)
    for i, a in enumerate(ks):
        for b_ in ks[i + 1:]:
            A, B = boxes[a], boxes[b_]
            ov = min(A[1], B[1]) - max(A[0], B[0])
            if abs(A[4] - B[4]) <= 2 * sp and ov >= 0.5 * min(A[1] - A[0], B[1] - B[0]):
                par[root(b_)] = root(a)
    groups = defaultdict(list)
    for k in ks:
        groups[root(k)].append(k)
    G = []
    for r in sorted(groups):
        mem = groups[r]
        bx0 = min(boxes[k][0] for k in mem)
        bx1 = max(boxes[k][1] for k in mem)
        y0 = min(boxes[k][2] for k in mem)
        y1 = max(boxes[k][3] for k in mem)
        ymid = float(np.mean([boxes[k][4] for k in mem]))
        G.append({"mem": mem, "box": [bx0, bx1, y0, y1], "ymid": ymid})
    # clip each group's box at the middle to the neighbouring staffs over the same x
    for g in G:
        bx0, bx1, y0, y1 = g["box"]
        for h in G:
            if h is g or min(bx1, h["box"][1]) - max(bx0, h["box"][0]) <= sp:
                continue
            mid = (g["ymid"] + h["ymid"]) / 2
            if abs(h["ymid"] - g["ymid"]) < 2 * sp:
                continue
            if h["ymid"] < g["ymid"]:
                y0 = max(y0, mid)
            else:
                y1 = min(y1, mid)
        g["box"] = [bx0, bx1, y0, y1]

    def group_of(x, y):
        for gi, g in enumerate(G):
            bx0, bx1, y0, y1 = g["box"]
            if bx0 < x < bx1 and y0 <= y <= y1:
                return gi
        return None
    # page components of the classes the ledger accounts for
    conf_of = lambda lab_, i: float(cm[lab_ == i].mean()) / 255.0

    def comp_list(mask, min_sp2):
        lab_, keep_, st_, cen_ = comps(mask & ink, min_sp2 * sp * sp)
        return [{"st": st_[i], "c": cen_[i], "lab": lab_, "i": i} for i in keep_]
    dots = comp_list(cls_is("dot"), 0.02)
    # a dot the net took for a (tiny) notehead: round, at most DOT_HEAD_MAX sp² (Ricordi
    # m. 2 T 72: the dot of a dotted half labelled notehead_hollow)
    for c in comp_list(cls_is(*HEADS), DOT_BIG):
        x, y, w, h, a_ = c["st"]
        if a_ <= DOT_HEAD_MAX * sp * sp and w <= 0.7 * sp and h <= 0.7 * sp:
            dots.append(c)
    accs = []
    acc_ids = [cid[n] for n in ACCS if n in cid]
    for a in comp_list(np.isin(pred, acc_ids), ACC_MIN):
        x, y, w, h, _ = a["st"]
        sub = pred[y:y + h, x:x + w][a["lab"][y:y + h, x:x + w] == a["i"]]
        kc = np.bincount(sub, minlength=len(names))
        a["kind"] = ACCS[names[int(np.argmax(kc))]]
        accs.append(a)
    rests = comp_list(cls_is("rest"), REST_MIN)
    scripts = comp_list(cls_is("script"), SCRIPT_MIN)
    # rest pieces 1 sp apart are one rest; script pieces (fermata arc + dot) likewise
    def merge(cs):
        cs = sorted(cs, key=lambda c: (c["c"][0], c["c"][1]))
        outl = []
        for c in cs:
            x, y, w, h, a_ = c["st"]
            for m in outl:
                if x <= m["x1"] + 0.8 * sp and m["x0"] <= x + w + 0.8 * sp and \
                        y <= m["y1"] + 0.8 * sp and m["y0"] <= y + h + 0.8 * sp:
                    m.update(x0=min(m["x0"], x), x1=max(m["x1"], x + w),
                             y0=min(m["y0"], y), y1=max(m["y1"], y + h))
                    m["parts"].append(c)
                    break
            else:
                outl.append({"x0": x, "x1": x + w, "y0": y, "y1": y + h, "parts": [c]})
        for m in outl:
            m["c"] = ((m["x0"] + m["x1"]) / 2, (m["y0"] + m["y1"]) / 2)
            m["conf"] = float(np.mean([conf_of(p["lab"], p["i"]) for p in m["parts"]]))
        return outl
    rests, scripts = merge(rests), merge(scripts)
    sym = ~np.isin(pred, [cid[n] for n in NOT_SYMBOL if n in cid]) & ink
    noise = cls_is("noise") & ink
    known = None
    page_extra = {}
    if noise_fn is not None:
        known = ink & (noise_fn(flat) >= int(round(noise_p * 255)))
        noise = noise | known

    def uarea(lab_, i, st_):
        """ink pixels of component i that are not known noise"""
        if known is None:
            return float(st_[4])
        x, y, w, h = (int(v) for v in st_[:4])
        return float(((lab_[y:y + h, x:x + w] == i) & ~known[y:y + h, x:x + w]).sum())
    k_ = max(1, int(round(PAPER_OPEN * sp)))
    paper_ink = cv2.morphologyEx(((pred == cid["paper"]) & ink).astype(np.uint8),
                                 cv2.MORPH_OPEN, np.ones((k_, k_), np.uint8))
    plab, pkeep, pst, pcen = comps(paper_ink, PAPER_MIN * sp * sp)
    unsure_px = sym & (cm < int(round(UNSURE_P * 255)))
    if known is not None:
        unsure_px &= ~known
        # watch: dots the noise model calls noise (hand-drawn dots, t9: 3-15 %)
        page_extra["dots_mostly_noise"] = sum(
            1 for d_ in dots if uarea(d_["lab"], d_["i"], d_["st"]) < 0.5 * d_["st"][4])
        page_extra["dots"] = len(dots)
    gap = C.COL_GAP[3] * sp
    wd = P["head_st"][:, 2][np.bincount(hcomp, minlength=len(P["head_st"])) == 1] \
        if len(hcomp) else []
    if len(wd):
        gap = float(np.clip(C.COL_GAP[0] * np.median(wd), C.COL_GAP[1] * sp, C.COL_GAP[2] * sp))
    page_groups = 0
    for gi, g in enumerate(G):
        bx0, bx1, y0, y1 = g["box"]
        ix0, ix1 = int(max(0, bx0)), int(min(wid, bx1))
        iy0, iy1 = int(max(0, y0)), int(min(hgt, y1))
        res = {k: {"signs": {}, "not_checked": set()} for k in g["mem"]}
        common = {}                                   # signs of unclaimed ink: every bar
        unexpl = np.zeros(len(names) + 1)             # sp² of unclaimed ink
        page_groups += 1
        notes = []
        for k in g["mem"]:
            for d in boxes[k][5]:
                notes.append((k, d))
        pit = [(k, d) for k, d in notes if not d["rest"]]
        # note columns (a chord member in its main note's column)
        cx, last = [], None
        for k, d in pit:
            if not (d["chord"] and last is not None):
                last = d["x"]
            cx.append(last)
        ncols = [[pit[i] for i in c] for c in C._columns(cx, gap)]
        nx = [float(np.median([d["x"] for _k, d in c])) for c in ncols]
        inb = [int(j) for j in range(len(hc_)) if group_of(hc_[j, 0], hc_[j, 1]) == gi]
        big = [j for j in inb if not small[hcomp[j]]]
        hcols = [[big[i] for i in c] for c in C._columns([hc_[j, 0] for j in big], gap)]
        hxs = [float(np.mean([hc_[j, 0] for j in c])) for c in hcols]
        amap = align_shift(nx, hxs, sp) if ncols and hcols else {}
        if len(ncols) >= 2 and len(hcols) == len(ncols) and len(amap) < len(ncols) and \
                max(abs(a - h) for a, h in zip(nx, hxs)) <= C.ORDER_MAX_DX * sp:
            amap = {i: i for i in range(len(ncols))}
        back = {h: c for c, h in amap.items()}

        def real_head(j):
            """off the staff by more than a space: only with a ledger line through it"""
            if abs(hc_[j, 1] - g["ymid"]) <= LEDGER_FROM * sp:
                return True
            x, y, w, h, _a = P["head_st"][hcomp[j]]
            e = int(round(0.4 * sp))
            return bool(ledgm[max(0, y - e):y + h + e, max(0, x - e):x + w + e].any())
        claimed_heads = {}                            # head index -> (bar k, note)
        for ci, col in enumerate(ncols):
            if ci not in amap:
                continue
            hs = sorted(hcols[amap[ci]], key=lambda j: hc_[j, 1])
            # distinct pitches top to bottom take the heads top to bottom
            slots = defaultdict(list)
            for k, d in col:
                slots[(d.get("octave") or 0) * 7 + "CDEFGAB".index(d["step"])
                      if d.get("step") else 0].append((k, d))
            sl = [slots[s] for s in sorted(slots, reverse=True)]
            if len(hs) >= len(sl):
                # the heads nearest the notes' own y, in order
                best = None
                for off in range(len(hs) - len(sl) + 1):
                    c_ = sum(abs(hc_[hs[off + i], 1] - np.mean([d["y"] for _k, d in s]))
                             for i, s in enumerate(sl))
                    if best is None or c_ < best[0]:
                        best = (c_, off)
                pairs = [(sl[i], hs[best[1] + i]) for i in range(len(sl))]
                extra = [j for j in hs if j not in [p[1] for p in pairs]]
            else:
                pairs = [(sl[i], hs[i]) for i in range(len(hs))]
                extra = []
            for s, j in pairs:
                claimed_heads[j] = s
            for j in extra:
                # an extra head next to a claimed one at the same height: unison / merged
                if any(abs(hc_[j, 1] - hc_[p, 1]) <= 0.3 * sp for _s, p in pairs):
                    claimed_heads[j] = None
                    continue
                if real_head(j):
                    put(common, "ink.head_unclaimed", P["head_conf"][hcomp[j]], hc_[j, 0], hc_[j, 1])
                else:
                    claimed_heads[j] = None
        for hj, col in enumerate(hcols):
            if hj in back:
                continue
            for j in col:
                if real_head(j):
                    put(common, "ink.head_unclaimed", P["head_conf"][hcomp[j]], hc_[j, 0], hc_[j, 1])
                else:
                    claimed_heads[j] = None
        # per claimed head: hollow / stem / breve / flags against the note's value
        dots_used = set()
        dot_c = np.array([d_["c"] for d_ in dots]) if dots else np.zeros((0, 2))
        dot_a = np.array([d_["st"][4] for d_ in dots]) / (sp * sp) if dots else np.zeros(0)
        col_of_head = {}
        for ci, col in enumerate(ncols):
            if ci in amap:
                for j in hcols[amap[ci]]:
                    col_of_head[j] = ci
        for j, s in sorted(claimed_heads.items()):
            if not s:
                continue
            i = hcomp[j]
            conf = float(P["head_conf"][i])
            bv = [base_value(d["dur"]) for _k, d in s]
            if any(v is None for v in bv) or len({v[0] for v in bv}) != 1:
                for k, _d in s:
                    res[k]["not_checked"].add("value: tuplet or unknown duration")
                continue
            base = bv[0][0]
            k0 = s[0][0]
            x, y, w, h, _a = P["head_st"][i]
            hf = float(P["hollow_frac"][i])
            one = conf >= CONF_MIN and hparts[j] == 1
            strong_hollow = hf > 0.75 and float(P["hole"][i]) >= C.HOLE_MIN
            strong_filled = hf < 0.25
            hollow_net = hf > 0.5
            hollow = bool(P["hollow"][i])
            sure = one and (strong_hollow or strong_filled)
            why = []
            det = C.head_duration(P, i, sp, why) if hparts[j] == 1 else None
            if one and ((base >= 2 and strong_filled) or (base < 2 and strong_hollow)):
                put(res[k0]["signs"], "ink.hollow_mismatch", conf, hc_[j, 0], hc_[j, 1])
            elif one and hollow_net and base >= 2:
                sides = breve_sides(ink, staff, stemm, x, y, w, h, hc_[j, 1], sp)
                stem = C.find_stem(P, i, sp)
                virt = int(i) in P.get("bridged", ()) or (stem is not None and stem[2] == 1)
                if sides and base < 8 or not sides and base >= 8:
                    put(res[k0]["signs"], "ink.breve_mismatch", conf, hc_[j, 0], hc_[j, 1])
                elif not sides and not virt and (stem is not None) != (base < 4):
                    # whole (no stem) read as half or the reverse
                    put(res[k0]["signs"], "ink.hollow_mismatch", conf, hc_[j, 0], hc_[j, 1])
            if not hollow and sure and base <= 1 and det is not None and \
                    not ({"beam_amb", "flag_amb", "stem_virtual", "dur_unread"} & set(why)):
                if abs(undot(det) - float(base)) > 1e-6:
                    put(res[k0]["signs"], "ink.flag_mismatch", conf, hc_[j, 0], hc_[j, 1])
        # dots per note column: right of its heads
        for ci, col in enumerate(ncols):
            if ci not in amap or not hcols[amap[ci]]:
                continue
            hs = hcols[amap[ci]]
            right_edge = max(P["head_st"][hcomp[j]][0] + P["head_st"][hcomp[j]][2] for j in hs)
            ys = [hc_[j, 1] for j in hs]
            win = []
            for q in range(len(dots)):
                dx = dot_c[q, 0] - right_edge
                dy = min(abs(dot_c[q, 1] - yy) for yy in ys)
                if 0 <= dx <= DOT_DX * sp and dy <= 0.7 * sp and dot_a[q] >= DOT_BIG:
                    win.append(q)
                elif -0.2 * sp <= dx <= 2.2 * sp and dy <= 1.0 * sp:
                    dots_used.add(q)                 # near: not stray, not decisive
            bv = [base_value(d["dur"]) for _k, d in col]
            if any(v is None for v in bv):
                dots_used.update(win)
                continue
            dotted = any(v[1] for v in bv)
            k0 = col[0][0]
            if win and not dotted:
                q = win[0]
                put(res[k0]["signs"], "ink.dot_unclaimed", conf_of(dots[q]["lab"], dots[q]["i"]),
                    dot_c[q, 0], dot_c[q, 1])
            elif dotted and not win and not any(
                    -0.2 * sp <= dot_c[q, 0] - right_edge <= 2.2 * sp
                    and min(abs(dot_c[q, 1] - yy) for yy in ys) <= 1.0 * sp
                    for q in range(len(dots))):
                d0 = next(d for _k, d in col if base_value(d["dur"])[1])
                put(res[next(k for k, d in col if d is d0)]["signs"], "ink.dot_missing",
                    float(np.mean([P["head_conf"][hcomp[j]] for j in hs])), hc_[hs[0], 0], hc_[hs[0], 1])
            dots_used.update(win)
        # staccato dots: above / below a head of the group
        for q in range(len(dots)):
            if q in dots_used or group_of(*dot_c[q]) != gi:
                continue
            if any(abs(dot_c[q, 0] - hc_[j, 0]) <= 0.8 * sp and 0.6 * sp <= abs(dot_c[q, 1] - hc_[j, 1])
                   <= 4.0 * sp for j in inb):
                dots_used.add(q)
        for q in range(len(dots)):
            if q not in dots_used and group_of(*dot_c[q]) == gi:
                unexpl[0] += uarea(dots[q]["lab"], dots[q]["i"], dots[q]["st"])
        # accidentals: before the nearest head on their right
        for a in accs:
            ax, ay = a["c"]
            if group_of(ax, ay) != gi:
                continue
            cand = [j for j in inb if 0.3 * sp <= hc_[j, 0] - ax <= 4.0 * sp
                    and abs(hc_[j, 1] - ay) <= 1.0 * sp]
            if not cand:
                unexpl[0] += uarea(a["lab"], a["i"], a["st"])
                continue
            j = min(cand, key=lambda j_: (hc_[j_, 0] - ax, abs(hc_[j_, 1] - ay), j_))
            s = claimed_heads.get(j)
            if not s or a["kind"] is None:
                continue
            alters = {d["alter"] for _k, d in s}
            conf = conf_of(a["lab"], a["i"])
            if a["kind"] not in alters and conf >= CONF_MIN:
                put(res[s[0][0]]["signs"], "ink.acc_unclaimed", conf, ax, ay)
        # unclaimed heads into the unexplained ink
        for j in inb:
            if j not in claimed_heads and not small[hcomp[j]]:
                unexpl[0] += uarea(P["head_lab"], P["head_ids"][hcomp[j]],
                                   P["head_st"][hcomp[j]]) / max(1, hparts[j])
        # rests against the reading's rests, in order
        rr = sorted(d["x"] for _k, d in notes if d["rest"])
        dr = sorted((r for r in rests if group_of(*r["c"]) == gi
                     and abs(r["c"][1] - g["ymid"]) <= REST_DY * sp), key=lambda r: r["c"][0])
        rmap = align_shift(rr, [r["c"][0] for r in dr], sp) if rr and dr else {}
        used = set(rmap.values())
        for q, r in enumerate(dr):
            if q not in used:
                put(common, "ink.rest_unclaimed", r["conf"], r["c"][0], r["c"][1])
                unexpl[0] += sum(uarea(p["lab"], p["i"], p["st"]) for p in r["parts"])
        # fermatas against the reading's
        ferm = [s_ for s_ in scripts if group_of(*s_["c"]) == gi
                and s_["x1"] - s_["x0"] >= FERMATA_W * sp
                and s_["x1"] - s_["x0"] >= FERMATA_ASPECT * (s_["y1"] - s_["y0"])]
        if marks is None:
            for k in g["mem"]:
                res[k]["not_checked"].add("fermata: the reading's marks not given")
        else:
            have = sum(int(marks.get(mark_key(bars[k]["id"]), {}).get("fermata", 0)) for k in g["mem"])
            for s_ in sorted(ferm, key=lambda s_: s_["c"][0])[have:]:
                put(common, "ink.fermata_unclaimed", s_["conf"], s_["c"][0], s_["c"][1])
                unexpl[0] += sum(uarea(p["lab"], p["i"], p["st"]) for p in s_["parts"])
        # ink the net calls paper (blobs), noise, unsure pixels
        for q in pkeep:
            if group_of(*pcen[q]) == gi:
                unexpl[0] += uarea(plab, q, pst[q])
        box_sym = int(sym[iy0:iy1, ix0:ix1].sum())
        u_sp2 = float(unexpl[0]) / (sp * sp)
        u_share = float(unexpl[0]) / max(1, box_sym)
        uns = float(unsure_px[iy0:iy1, ix0:ix1].sum()) / max(1, box_sym)
        nz = float(noise[iy0:iy1, ix0:ix1].sum()) / (sp * sp)
        if u_sp2 >= UNEXPLAINED_SP2:
            put(common, "ink.unexplained", 1.0 - min(1.0, UNEXPLAINED_SP2 / max(u_sp2, 1e-9)),
                (bx0 + bx1) / 2, (y0 + y1) / 2)
        if uns >= UNSURE_SHARE:
            put(common, "ink.unsure", 1.0 - uns, (bx0 + bx1) / 2, (y0 + y1) / 2)
        for k in g["mem"]:
            r = res[k]
            for name, s in common.items():
                t = r["signs"].setdefault(name, {"n": 0, "cs": [], "pos": []})
                t["n"] += s["n"]
                t["cs"] += s["cs"]
                t["pos"] += s["pos"]
            out[bars[k]["id"]] = {
                "checked": True,
                "signs": {n: {"n": s["n"], "conf": round(float(np.mean(s["cs"])), 3),
                              "pos": sorted(s["pos"])} for n, s in sorted(r["signs"].items())},
                "unexplained_sp2": round(u_sp2, 2), "unexplained_share": round(u_share, 4),
                "unsure_share": round(uns, 4), "noise_sp2": round(nz, 2),
                "staff_bars": len(g["mem"]), "not_checked": sorted(r["not_checked"])}
    return out, dict({"staff_space": round(sp, 2), "groups": page_groups}, **page_extra)


def noise_map(path, cache_file, state):
    """flat page -> P(noise) (uint8 0-255) of the noise model, cached by image and model."""
    def fn(flat):
        if cache_file and os.path.exists(cache_file):
            return np.load(cache_file)["pn"]
        import torch
        import torch.nn.functional as F
        from . import staffspace
        from .detector import predict_logits
        if "model" not in state:
            state["model"], names = load_det(path)
            if "noise" not in names:
                raise ValueError(f"{path}: no class named 'noise'")
            state["k"] = names.index("noise")
        g, f = staffspace.normalize(flat)
        lo = predict_logits(state["model"], g)
        if f != 1.0:
            lo = F.interpolate(lo[None], size=flat.shape, mode="bilinear", align_corners=False)[0]
        pn = (torch.softmax(lo, 0)[state["k"]] * 255).round().numpy().astype(np.uint8)
        if cache_file:
            np.savez_compressed(cache_file, pn=pn)
        return pn
    return fn


def mark_key(bid):
    """"P6/s1/b17" -> "P6/b17" (the marks file is per part and bar)."""
    p, _s, b = bid.split("/")
    return f"{p}/{b}"


def main():
    from . import reader_data as D
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", default=DEFAULT_DET)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", default=None, help="directory for class + confidence maps")
    ap.add_argument("--marks", default=None, help="the reading's fermatas per part and bar")
    ap.add_argument("--noise-model", default=None,
                    help="opt-in: a detector with a 'noise' class (e.g. synth/model/"
                         "unet_det_N_v11noise_t9.pt); ink it calls noise with P >= --noise-p "
                         "counts as explained (reported as noise_sp2); the class maps stay --det's")
    ap.add_argument("--noise-p", type=float, default=NOISE_P)
    ap.add_argument("files", nargs="*", help="page images, named only for farm uploads")
    a = ap.parse_args()
    if not os.path.isabs(a.det) and not os.path.exists(a.det):
        a.det = os.path.join(D.WORK, a.det)
    if a.noise_model and not os.path.isabs(a.noise_model) and not os.path.exists(a.noise_model):
        a.noise_model = os.path.join(D.WORK, a.noise_model)
    import cv2
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    with open(a.manifest, encoding="utf-8") as f:
        man = json.load(f)
    marks = None
    if a.marks:
        with open(a.marks, encoding="utf-8") as f:
            marks = json.load(f)
    base = os.path.dirname(os.path.abspath(a.manifest))
    det_sha = sha256(a.det)
    model, names = None, None
    from .detector_train import PIX_CLASSES_V5
    pages = defaultdict(list)
    order = []
    for pg in man["pages"] + man.get("empty", []):
        if pg["image"] not in pages:
            order.append(pg["image"])
        pages[pg["image"]] += pg["bars"]
    result, stats = {}, []
    noise_sha = sha256(a.noise_model) if a.noise_model else None
    noise_state = {}
    for image in order:
        img = os.path.normpath(os.path.join(base, image))
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        bars = [dict(b, notes=[dict(d) for d in b["notes"]]) for b in pages[image]]
        cf = None
        if a.cache:
            os.makedirs(a.cache, exist_ok=True)
            cf = os.path.join(a.cache, sha256(img)[:24] + "-" + det_sha[:12] + "-ink.npz")
        if names is None:
            if cf is None or not os.path.exists(cf) or a.det.endswith(".onnx"):
                model, names = load_det(a.det)
            else:
                ck = torch.load(a.det, map_location="cpu", weights_only=False)
                names = list(ck.get("classes", PIX_CLASSES_V5))
        if model is None and (cf is None or not os.path.exists(cf)):
            model, names = load_det(a.det)
        if gray is None:
            for b in bars:
                result[b["id"]] = {"checked": False, "signs": {},
                                   "not_checked": ["all: page image not readable"]}
            continue
        nfn = None
        if a.noise_model:
            ncf = os.path.join(a.cache, sha256(img)[:24] + "-" + noise_sha[:12] + "-noise.npz") \
                if a.cache else None
            nfn = noise_map(a.noise_model, ncf, noise_state)
        res, st = page_ledger(gray, bars, model, names, marks, cf, nfn, a.noise_p)
        result.update(res)
        st.update(image=image, bars=len(bars))
        stats.append(st)
    doc = {"version": VERSION, "det": os.path.basename(a.det), "det_sha256": det_sha,
           "classes": len(names or []),
           "constants": {"DOT_DX": DOT_DX,
                         "UNEXPLAINED_SP2": UNEXPLAINED_SP2, "UNSURE_P": UNSURE_P,
                         "UNSURE_SHARE": UNSURE_SHARE, "CONF_MIN": CONF_MIN},
           "bars": result, "pages": stats}
    if a.noise_model:
        doc.update(noise_model=os.path.basename(a.noise_model), noise_model_sha256=noise_sha,
                   noise_p=a.noise_p)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=0, sort_keys=True)
        f.write("\n")
    os.replace(tmp, a.out)
    n = sum(1 for v in result.values() if v["checked"])
    fired = defaultdict(int)
    for v in result.values():
        for s in v["signs"]:
            fired[s] += 1
    print(f"{a.out}: {len(result)} bars, {n} checked; " +
          ", ".join(f"{k} {v}" for k, v in sorted(fired.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
