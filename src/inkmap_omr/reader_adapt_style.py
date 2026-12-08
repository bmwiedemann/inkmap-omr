#!/usr/bin/env python3
"""E15: measure the print style of one source (document) from its own pages.

Anchors are the reading's notes (the checker manifest of an omrpipe job,
out/manifest.json: per bar the notes with their positions and durations):
where homr has a half, whole or longer note there should be a hollow head,
where it has a shorter one a filled head.  Masks are the detector's class
maps (labels v5: 1 staff, 2 filled head, 3 stem, 13 beam, 16 hollow head),
cached by image and detector hash as reader_job.py caches them, so a run
after the reader step or the adaptation's label pass costs no detector time.
Nothing is a per-print constant: every length is measured in px on its page
and divided by that page's staff space (refined on the staff mask, as the
reader does).

Measured per source (median, p10, p90 and the count of each):
  staff space (px); staff line, stem and beam thickness (staff spaces);
  filled heads: width, height, tilt (degrees, positive = rising to the
    right; only for heads with an axis ratio of at least ROUND), axis ratio,
    from the head mask's pixels that are ink;
  hollow heads (generalized from work/hollow/measure.py, the Requiem hand
    measurement of 1 Dec 2026): the paper hole within 0.7 sp of homr's
    head, the ink ring around it, along the hole's centre row and column:
    width, height, outline weight top/bottom/left/right, slit (hole)
    height and width, tilt of the hole; and the share of homr's hollow
    notes where the detector has a hollow-head pixel within 0.5 sp;
  ink and binarization: binary or grey (share of pixels at the two extreme
    grey levels, from BINARY on: binary), Otsu threshold, ink and paper level, contrast, ink cover.
A measurement from fewer than MIN_N samples is reported with "sure": false.

The result is recorded for later use (detector ranges, a later detector
fine-tune: synth_style.py); nothing here changes a reading.

Usage: reader_adapt_style.py --manifest JOB/out/manifest.json [--manifest ...]
           --out style.json [--source NAME] [--det detector.pt] [--cache DIR]
           [--threads 4] [--max-pages 40]
Pages are taken in an order spread evenly over the source (first, last, middle,
quarters, ...) until ENOUGH_HOLLOW hollow and ENOUGH_FILLED filled heads are
measured or --max-pages pages are read.  Deterministic: that page order, notes
in manifest order; the same bytes on every run with the same maps.
"""
import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_data as D  # noqa: E402

DEFAULT_DET = os.path.join(D.WORK, "synth", "model", "unet_det_N_v9gen2.pt")
STAFF, HEAD, STEM, BEAM, HOLLOW = 1, 2, 3, 13, 16
BINARY = 0.95             # share of pixels at the two extreme grey levels: a binarized scan
MIN_N = 20                 # fewer samples than this: the number is not sure
MAX_PER_PAGE = 60          # anchors of one kind per page (pages weigh alike)
ENOUGH_HOLLOW, ENOUGH_FILLED = 120, 300     # pages are read until both are measured
                                            # (the hand measurement had 125 hollow heads)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(values, nd=4):
    v = np.asarray([x for x in values if x is not None], float)
    if not len(v):
        return {"n": 0, "sure": False}
    return {"median": round(float(np.median(v)), nd),
            "p10": round(float(np.percentile(v, 10)), nd),
            "p90": round(float(np.percentile(v, 90)), nd),
            "n": int(len(v)), "sure": bool(len(v) >= MIN_N)}


def runs_1d(arr):
    """(start, length) of the True runs of a 1-D boolean array."""
    a = np.concatenate([[0], arr.astype(np.int8), [0]])
    d = np.diff(a)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s.tolist(), (e - s).tolist()))


def ink_style(gray):
    """Binarization and ink of a page."""
    import cv2
    t, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    lo, hi = int(np.flatnonzero(hist)[0]), int(np.flatnonzero(hist)[-1])
    extreme = (hist[lo] + hist[hi]) / hist.sum()
    ink = gray[bw > 0]
    paper = gray[bw == 0]
    return {"extreme_share": float(extreme), "otsu": float(t),
            "ink_level": float(np.median(ink)) if ink.size else None,
            "paper_level": float(np.median(paper)) if paper.size else None,
            "cover": float(bw.mean()),
            "grey_levels": int((hist > 0).sum())}, bw.astype(bool)


def line_thickness(bw, mask, sp, longest, cols=200):
    """Vertical ink runs that overlap `mask` (staff lines, beams) in up to
    `cols` evenly spaced columns, in staff spaces; runs longer than `longest`
    staff spaces (a head or a stem on the line) are left out."""
    H, W = bw.shape
    out = []
    for x in np.linspace(0, W - 1, min(cols, W)).astype(int):
        m = mask[:, x]
        if not m.any():
            continue
        for s, n in runs_1d(bw[:, x]):
            if m[s:s + n].mean() >= 0.5 and n <= longest * sp:
                out.append(n / sp)
    return out


def stem_thickness(bw, mask, sp, rows=300):
    """Horizontal ink runs of the stem mask's rows, in staff spaces (runs
    wider than 0.5 sp: a head or a beam, left out)."""
    H, W = bw.shape
    ys = np.flatnonzero(mask.any(1))
    out = []
    for y in ys[np.linspace(0, len(ys) - 1, min(rows, len(ys))).astype(int)] if len(ys) else []:
        m = mask[y]
        for s, n in runs_1d(bw[y]):
            if m[s:s + n].mean() >= 0.5 and n <= 0.5 * sp:
                out.append(n / sp)
    return out


ROUND = 1.1               # a blob less elongated than this has no tilt worth reporting


def moments_tilt(ys, xs, elong=False):
    """Angle of the major axis of a pixel set in degrees, positive = rising to
    the right (image rows grow downward), in (-90, 90]; None for a blob about
    as wide as high in every direction (axis ratio below ROUND), whose axis
    is noise.  elong: (angle, axis ratio)."""
    if len(xs) < 5:
        return (None, None) if elong else None
    x = xs - xs.mean()
    y = ys - ys.mean()
    mu20, mu02, mu11 = (x * x).mean(), (y * y).mean(), (x * y).mean()
    d = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + d, (mu20 + mu02) / 2 - d
    ratio = float(np.sqrt(l1 / l2)) if l2 > 1e-9 else None
    th = None
    if ratio is not None and ratio >= ROUND:
        th = float(-0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02)))
    return (th, ratio) if elong else th


def filled_head(bw, cls, x, y, sp):
    """The head mask's component nearest (x, y) within 0.7 sp, its ink
    pixels: (width, height in sp, tilt)."""
    import cv2
    r = int(round(1.5 * sp))
    y0, x0 = max(0, y - r), max(0, x - r)
    sub = (cls[y0:y + r, x0:x + r] == HEAD)
    if not sub.any():
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, n):
        d = np.hypot(cen[i][0] + x0 - x, cen[i][1] + y0 - y)
        if d < 0.7 * sp and st[i][4] >= 0.1 * sp * sp and (best is None or d < best[0]):
            best = (d, i)
    if best is None:
        return None
    comp = (lab == best[1]) & bw[y0:y + r, x0:x + r]
    ys, xs = np.nonzero(comp)
    if len(xs) < 5:
        return None
    w = (xs.max() - xs.min() + 1) / sp
    h = (ys.max() - ys.min() + 1) / sp
    if not (0.6 < w < 3.0 and 0.4 < h < 2.0):
        return None
    return (w, h) + moments_tilt(ys.astype(float), xs.astype(float), elong=True)


def hollow_head(bw, x, y, sp):
    """work/hollow/measure.py with every constant in staff spaces: the paper
    hole within 0.7 sp of (x, y), the ink ring touching it, runs along the
    hole's centre row and column."""
    import cv2
    r = int(round(2.0 * sp))
    if y - r < 0 or x - r < 0 or y + r > bw.shape[0] or x + r > bw.shape[1]:
        return None
    ink = bw[y - r:y + r, x - r:x + r].astype(np.uint8)
    n2, lab, st, cen = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    best = None
    a_lo, a_hi = 0.005 * sp * sp, 1.0 * sp * sp
    for i in range(1, n2):
        xx, yy, w, h, a = st[i]
        if xx == 0 or yy == 0 or xx + w >= 2 * r or yy + h >= 2 * r:
            continue
        if not (a_lo <= a <= a_hi):
            continue
        d = np.hypot(cen[i][0] - r, cen[i][1] - r)
        if d < 0.7 * sp and (best is None or d < best[0]):
            best = (d, i)
    if best is None:
        return None
    i = best[1]
    _hx, _hy, hw, hh, _ha = st[i]
    hole = (lab == i).astype(np.uint8)
    zone = cv2.dilate(hole, np.ones((3, 3), np.uint8)) & ink
    n3, lab3, st3, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    ids = sorted(set(lab3[zone > 0].ravel().tolist()) - {0})
    if not ids:
        return None
    k = max(ids, key=lambda j: (st3[j][4], -j))
    comp = lab3 == k
    cy, cx = int(cen[i][1]), int(cen[i][0])
    row, col = comp[cy], comp[:, cx]

    def run(arr, start, step):
        j, c = start, 0
        while 0 <= j < len(arr) and not arr[j]:
            j += step
        while 0 <= j < len(arr) and arr[j]:
            j += step
            c += 1
        return c, j
    t_top, jt = run(col, cy, -1)
    t_bot, jb = run(col, cy, 1)
    t_l, jl = run(row, cx, -1)
    t_r, jr = run(row, cx, 1)
    H, W = jb - jt - 1, jr - jl - 1
    if not (0.5 * sp < W < 3 * sp and 0.4 * sp < H < 2 * sp):
        return None
    ys, xs = np.nonzero(hole)
    return {"width": W / sp, "height": H / sp, "outline_top": t_top / sp,
            "outline_bottom": t_bot / sp, "outline_left": t_l / sp,
            "outline_right": t_r / sp, "slit_width": hw / sp, "slit_height": hh / sp,
            "tilt": moments_tilt(ys.astype(float), xs.astype(float))}


def page_maps(img, gray, det_path, det_sha, cache, state):
    cls = None
    if cache:
        os.makedirs(cache, exist_ok=True)
        cf = os.path.join(cache, sha256(img)[:24] + "-" + det_sha[:12] + ".npz")
        if os.path.exists(cf):
            cls = np.load(cf)["cls"]
    if cls is None:
        if state.get("det") is None:
            from .detector import load_model
            state["det"] = load_model(det_path, fine=True)
        cls = D.predict_dev(state["det"], gray)
        if cache:
            np.savez_compressed(cf, cls=cls)
    return cls


def spread(n):
    """0..n-1 in an order that covers the range evenly at every prefix (first, last,
    middle, quarters, ...): a source read only partly is still sampled all over."""
    order, seen, k = [], set(), 1
    while len(order) < n:
        for i in np.linspace(0, n - 1, k + 1).round().astype(int).tolist():
            if i not in seen:
                seen.add(i)
                order.append(i)
        k *= 2
    return order


def measure(manifests, det_path=DEFAULT_DET, cache=None, threads=4, max_pages=40,
            source=None):
    import cv2
    import torch
    from . import staffspace
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(threads)
    det_sha = sha256(det_path)
    pages = []
    for mp in manifests:
        with open(mp, encoding="utf-8") as f:
            man = json.load(f)
        base = os.path.dirname(os.path.abspath(mp))
        for pg in man["pages"]:
            pages.append((os.path.normpath(os.path.join(base, pg["image"])), pg["bars"]))
    order = spread(len(pages))
    acc = {k: [] for k in ("sp", "line", "stem", "beam", "fw", "fh", "ft", "fe")}
    hol = []
    found = [0, 0]
    inks = []
    state = {}
    for pi in order:
        if max_pages and len(inks) >= max_pages:
            break
        if len(hol) >= ENOUGH_HOLLOW and len(acc["fw"]) >= ENOUGH_FILLED:
            break
        img, bars = pages[pi]
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        cls = page_maps(img, gray, det_path, det_sha, cache, state)
        sp = D.refine_sp(cls == STAFF, staffspace.estimate(gray)[0] or 20.0)
        ink, bw = ink_style(gray)
        inks.append(ink)
        acc["sp"].append(sp)
        acc["line"] += line_thickness(bw, cls == STAFF, sp, 0.6)
        acc["beam"] += line_thickness(bw, cls == BEAM, sp, 1.5)
        acc["stem"] += stem_thickness(bw, cls == STEM, sp)
        nf = nh = 0
        for b in bars:
            for n in b["notes"]:
                if n.get("rest") or n.get("x") is None or n.get("chord"):
                    continue
                x, y, du = int(n["x"]), int(n["y"]), Fraction(n["dur"])
                if du >= 2:
                    if nh >= MAX_PER_PAGE:
                        continue
                    nh += 1
                    r = max(1, int(round(0.5 * sp)))
                    win = cls[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
                    found[1] += 1
                    found[0] += bool((win == HOLLOW).any())
                    m = hollow_head(bw, x, y, sp)
                    if m:
                        hol.append(m)
                elif nf < MAX_PER_PAGE:
                    m = filled_head(bw, cls, x, y, sp)
                    if m:
                        nf += 1
                        acc["fw"].append(m[0])
                        acc["fh"].append(m[1])
                        acc["ft"].append(m[2])
                        acc["fe"].append(m[3])
        print(f"{img}: sp {sp:.2f}, filled {nf}, hollow anchors {nh}", flush=True)
    extreme = [i["extreme_share"] for i in inks]
    share = float(np.median(extreme)) if extreme else None
    out = {
        "version": 1, "source": source,
        "detector": os.path.basename(det_path), "detector_sha256": det_sha,
        "pages_used": len(inks), "pages_in_manifests": None,
        "staff_space_px": stats(acc["sp"], 3),
        "staff_line_sp": stats(acc["line"]),
        "stem_sp": stats(acc["stem"]),
        "beam_sp": stats(acc["beam"]),
        "head_filled": {"width_sp": stats(acc["fw"]), "height_sp": stats(acc["fh"]),
                        "tilt_deg": stats(acc["ft"], 2), "axis_ratio": stats(acc["fe"], 3)},
        "head_hollow": {k + ("_deg" if k == "tilt" else "_sp"): stats(
            [h[k] for h in hol], 2 if k == "tilt" else 4)
            for k in ("width", "height", "slit_height", "slit_width", "outline_top",
                      "outline_bottom", "outline_left", "outline_right", "tilt")},
        "hollow_found_by_detector": {"found": found[0], "anchors": found[1],
                                     "share": round(found[0] / found[1], 4) if found[1] else None},
        "ink": {"binary": None if share is None else bool(share >= BINARY),
                "binary_rule": f"at least {BINARY} of the pixels at the page's darkest or "
                               "lightest grey (a 1-bit scan rendered to grey keeps a few "
                               "edge levels: Requiem 1.000, BGA 0.983, Ricordi 0.976)",
                "extreme_share": stats(extreme), "otsu": stats([i["otsu"] for i in inks], 1),
                "ink_level": stats([i["ink_level"] for i in inks], 1),
                "paper_level": stats([i["paper_level"] for i in inks], 1),
                "contrast": stats([i["paper_level"] - i["ink_level"] for i in inks
                                   if i["ink_level"] is not None], 1),
                "cover": stats([i["cover"] for i in inks]),
                "grey_levels": stats([i["grey_levels"] for i in inks], 0)},
        "sure_from_n": MIN_N,
        "note": "lengths in staff spaces of their own page; median, p10, p90, n; "
                "sure = at least sure_from_n samples. Anchors: the reading's notes "
                "(half and longer: hollow heads, shorter: filled heads); masks: the detector named.",
    }
    out["pages_in_manifests"] = sum(len(json.load(open(mp, encoding="utf-8"))["pages"])
                                    for mp in manifests)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--det", default=DEFAULT_DET)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-pages", type=int, default=40)
    a = ap.parse_args()
    if not os.path.isabs(a.det) and not os.path.exists(a.det):
        a.det = os.path.join(D.WORK, a.det)
    res = measure(a.manifest, a.det, a.cache, a.threads, a.max_pages, a.source)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, a.out)
    hh = res["head_hollow"]
    print(json.dumps({"staff_space_px": res["staff_space_px"].get("median"),
                      "hollow_w": hh["width_sp"].get("median"),
                      "hollow_h": hh["height_sp"].get("median"),
                      "slit": hh["slit_height_sp"].get("median"),
                      "n_hollow": hh["width_sp"]["n"], "binary": res["ink"]["binary"]}))


if __name__ == "__main__":
    main()
