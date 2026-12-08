#!/usr/bin/env python3
"""E11c survey of page images: what is on a page, without any reading by homr.

For every page image: the detector's class maps (v9gen2 by default), the staffs in its
staff mask (reader_data.find_staves), which staffs form a system, and per staff what the
map reader (v4 by default) reads: clef, key, time, number of bars, notes. Page-level
facts for a work manifest draft and for completeness accounting:

- systems: adjacent staffs are one system when something printed joins them in the
  gap between them: a column of ink that crosses the whole gap near the staffs' left
  end (the system's start line or a brace/bracket), or a barline of the detector's
  barline classes that crosses the whole gap anywhere. A staff joined to nothing is a
  system of one staff (measured: a 1-bit Breitkopf page joins at 0.88 where the line
  breaks, a choir/piano gap of a vocal score at 1.0, two systems at 0.09). Where a homr layout file lies next to the image, its systems
  are reported too ("layout_systems"), so the two can be held against each other.
- per system: bars by the reader (the most frequent bar count of its staffs) and the
  spread of the counts; whether the first system starts further right than the others
  (an indent: a movement or piece starts) and whether the last system ends in a
  double barline (a movement ends).
- the page: music ink share, the text-class share above the first staff (a title),
  "empty" when no staff is found.

Output, one JSON file (--out): {"version": 1, "detector", "detector_sha256", "model",
"model_sha256", "pages": [{"image", "sp", "staves": [{"y", "x0", "x1", "clef", "key",
"time", "bars", "notes", "conf"}], "systems": [[staff index, ...]], "system_bars":
[n, ...], "system_bars_spread": [[lo, hi], ...], "indent": bool, "final_double": bool,
"title_ink": float, "ink": float, "system_info": [{"left", "right", "indent",
"double_end"}], "empty": bool, "layout_systems": [n staffs, ...] |
null}]}. Uncertainty: every staff carries the reader's lowest bar confidence ("conf"),
every system the spread of its staffs' bar counts; the drafter turns those into
per-field confidences.

Usage: survey.py --out survey.json [--det D] [--model M] [--threads 4]
           [--cache DIR] IMAGE...
       survey.py --regroup survey.json --out survey2.json
Deterministic on one CPU family (no sampling, fixed order).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_data as D  # noqa: E402

DEFAULT_MODEL = os.path.join(D.WORK, "synth", "e11c", "model_v4", "reader.pt")
DEFAULT_DET = os.path.join(D.WORK, "synth", "model", "unet_det_N_v9gen2.pt")
BARLINE = (26, 27, 28)         # v5 classes barline, barline_double, barline_repeat
DOUBLE = (27, 28)
TEXT = 11
MIN_SP, MAX_SP = 5.0, 80.0     # staff space (px) the detector is run at; outside: no staffs
SAME_GAPS, GAP_JOIN = 1.38, 1.3      # see group()
ALIGN = 0.0                          # barline alignment test, off: see group()
CLEF_CODE = {"treble": "G2", "bass": "F4", "soprano": "C1", "alto": "C3", "tenor": "C4",
             "treble_8": "G2-8"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def staff_y(st, x):
    return float(np.interp(x, st[2], st[3]))


def joined(a, b, ink, cls, sp):
    """Whether staffs a (above) and b are joined by something printed across the gap."""
    lo_x, hi_x = max(a[0], b[0]), min(a[1], b[1])
    if hi_x <= lo_x:
        return False
    H, W = ink.shape

    def crosses(cols, mask):
        best = 0.0
        for x in cols:
            x = int(x)
            if not 0 <= x < W:
                continue
            top = int(round(staff_y(a, x) + 2 * sp))
            bot = int(round(staff_y(b, x) - 2 * sp))
            if bot - top < 2:
                return 1.0                  # staffs touch: one system
            col = mask[max(0, top):min(H, bot), max(0, x - 1):x + 2].any(1)
            best = max(best, float(col.mean()))
        return best
    # near the left end: the system's start line, a bracket or a brace
    left = int(min(a[0], b[0]))
    cols = range(max(0, left - int(3 * sp)), min(W, left + int(1.5 * sp)))
    if crosses(cols, ink) >= 0.8:      # a 1-bit scan breaks a thin line in places
        return True
    if cls is None:
        return False
    # a barline through the gap anywhere
    bar = np.isin(cls, BARLINE)
    xs = np.flatnonzero(bar[int(staff_y(a, lo_x) + 2 * sp):int(staff_y(b, lo_x) - 2 * sp) + 1]
                        .any(0)) if staff_y(b, lo_x) - staff_y(a, lo_x) > 4 * sp else []
    xs = [x for x in xs if lo_x <= x <= hi_x]
    return crosses(xs[::2], bar) >= 0.9 if len(xs) else False


def barline_xs(ink, st, sp):
    """x of the barlines of a staff, from the ink: columns dark over the whole staff
    height (top to bottom line) and light one staff space above and below it (a stem
    goes on beyond the staff, a barline stops at it); runs of such columns are one."""
    x0, x1 = int(st[0]), int(st[1])
    H, W = ink.shape
    out, run = [], []
    for x in range(max(0, x0), min(W, x1)):
        yc = staff_y(st, x)
        top, bot = int(round(yc - 2 * sp)), int(round(yc + 2 * sp))
        if top - int(sp) < 0 or bot + int(sp) >= H:
            continue
        col = ink[top:bot + 1, x]
        above = ink[top - int(sp):top - int(0.4 * sp), x].mean()
        below = ink[bot + int(0.4 * sp):bot + int(sp), x].mean()
        if col.mean() >= 0.75 and above < 0.5 and below < 0.5:
            run.append(x)
        elif run:
            out.append(sum(run) / len(run))
            run = []
    if run:
        out.append(sum(run) / len(run))
    return out


def group(entry, found, ink, cls, sp, old=None):
    """Systems of a page and what follows from them (system_bars and their spread,
    indent, system_info, final_double), into entry. Two adjacent staffs are one system
    when something printed joins them (joined()), or when the page's gaps between staffs
    are all alike (largest below SAME_GAPS x smallest: a full score of one system per page
    whose staffs no line joins, as the 1-bit Breitkopf Requiem) and this gap is below
    GAP_JOIN x their median (the barline alignment test aligned() is off, ALIGN 0: on the
    Requiem it kept 100 of 125 pages one system, and it did not keep a single-voice page of
    one staff per system apart either; such a page is joined and must be fixed by hand) (a page of a
    single voice, one staff per system, has alike gaps but barlines anywhere). Measured on 125 Requiem pages of 12 staffs in one system: 98
    one system by joining alone, 105 with the gap rule at SAME_GAPS 1.38 (115 at 1.6); the
    vocal score (Ricordi) has pages of solo + piano systems whose gaps differ by only 1.40,
    which 1.6 would join, so 1.38 it is.
    cls None (a regroup from a saved survey): no barline test, double barlines taken
    from `old` system_info where a system ends on the same staff."""
    staves = entry["staves"]
    gaps = [found[i][4] - found[i - 1][4] for i in range(1, len(found))]
    alike = bool(gaps) and max(gaps) < SAME_GAPS * min(gaps)
    med = float(np.median(gaps)) if gaps else 0.0
    bxs = {}

    def aligned(a, b):
        """Share of the barlines of staff a that have one of staff b within a staff space."""
        for k in (a, b):
            if k not in bxs:
                bxs[k] = barline_xs(ink, found[k], sp)
        xa, xb = sorted((bxs[a], bxs[b]), key=len)
        hits = sum(1 for x in xa if any(abs(x - y) <= sp for y in xb))
        # stems and note columns pass the ink test too: at least two barlines in common,
        # and a third of the shorter list (a single voice per staff meets ~6 % by chance)
        return hits / len(xa) if hits >= 2 else 0.0
    systems = []
    for i, st in enumerate(found):
        if systems and (joined(found[i - 1], st, ink, cls, sp)
                        or (alike and gaps[i - 1] < GAP_JOIN * med and (ALIGN <= 0 or aligned(i - 1, i) >= ALIGN))):
            systems[-1].append(i)
        else:
            systems.append([i])
    entry["systems"] = systems
    sb, spread = [], []
    for s in systems:
        # staffs with notes only: on a staff of whole-bar rests (a tacet instrument)
        # the reader's bar count is not to be trusted
        counts = [staves[i]["bars"] for i in s if staves[i].get("bars") and staves[i].get("notes")] \
            or [staves[i]["bars"] for i in s if staves[i].get("bars")]
        sb.append(Counter(counts).most_common(1)[0][0] if counts else None)
        spread.append([min(counts), max(counts)] if counts else None)
    entry["system_bars"], entry["system_bars_spread"] = sb, spread
    lefts = [min(found[i][0] for i in s) for s in systems]
    old_double = {}
    for s_old, inf in zip((old or {}).get("systems", []), (old or {}).get("system_info", [])):
        old_double[s_old[-1]] = inf.get("double_end", False)
    # per system: left and right end, an indent against the page's other systems, a
    # double (or repeat) barline at its right end (a movement or piece may end there)
    sys_info = []
    for k, s in enumerate(systems):
        right = int(max(found[i][1] for i in s))
        if cls is not None:
            y0 = int(min(found[i][4] for i in s) - 2 * sp)
            y1 = int(max(found[i][4] for i in s) + 2 * sp)
            win = cls[max(0, y0):y1, max(0, right - int(3 * sp)):right + int(2 * sp)]
            double = bool(np.isin(win, DOUBLE).sum() > 4 * sp * sp)
        else:
            double = bool(old_double.get(s[-1], False))
        others = [x for j, x in enumerate(lefts) if j != k]
        sys_info.append({"left": int(lefts[k]), "right": right,
                         "indent": bool(others and lefts[k] - float(np.median(others)) > 3 * sp),
                         "double_end": double})
    entry["system_info"] = sys_info
    entry["indent"] = bool(len(lefts) > 1 and lefts[0] - float(np.median(lefts[1:])) > 3 * sp)
    entry["final_double"] = bool(sys_info and sys_info[-1]["double_end"])
    return entry


def regroup(path, out):
    """The systems of a saved survey again (group()), from its staffs and the images."""
    import cv2
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for pg in data["pages"]:
        if not pg.get("staves"):
            continue
        gray = cv2.imread(pg["image"], cv2.IMREAD_GRAYSCALE)
        found = [(st["x0"], st["x1"], np.array([st["x0"], st["x1"]], np.float32),
                  np.array([st["y"], st["y"]], np.float32), st["y"]) for st in pg["staves"]]
        old = {"systems": pg.get("systems"), "system_info": pg.get("system_info")}
        group(pg, found, gray < 128, None, pg["sp"], old)
    data["regrouped"] = True
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    return 0


def layout_systems(path):
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None
    return [len(s.get("staffs", [])) for s in lay.get("systems", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--det", default=DEFAULT_DET)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--no-reader", action="store_true", help="staffs and systems only")
    ap.add_argument("--regroup", help="a saved survey: its systems again (group()), no detector")
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    if a.regroup:
        return regroup(a.regroup, a.out)
    for name in ("model", "det"):
        path = getattr(a, name)
        if not os.path.isabs(path) and not os.path.exists(path):
            setattr(a, name, os.path.join(D.WORK, path))
    import cv2
    import torch
    from . import staffspace
    from .detector import load_model
    from .reader_model import load, strip_input
    from .reader_eval import read_strip, staff_bars
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    det_sha = sha256(a.det)
    model = mode_in = prefix = None
    if not a.no_reader:
        model, ck = load(a.model)
        mode_in = ck.get("input", "maps")
        prefix = [T.TOK["ctx:?"]] if model.cfg["n_vocab"] > T.N_VOCAB_V1 else None
    det = None
    pages = []
    for img in a.images:
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        est = staffspace.estimate(gray)[0]
        if not est or not MIN_SP <= est <= MAX_SP:
            # no plausible staff space: no staffs (a title or text page); the detector would
            # scale the page to an absurd size (a title page gave 3 px: 72 GB)
            pages.append({"image": img, "sp": round(float(est or 0), 2), "ink": round(float((gray < 128).mean()), 5),
                          "empty": True, "staves": [], "systems": [], "system_bars": [],
                          "system_bars_spread": [], "system_info": [], "indent": False,
                          "final_double": False, "title_ink": 0.0, "no_staff_space": True,
                          "layout_systems": layout_systems(os.path.splitext(img)[0] + ".layout.json")})
            print(f"{img}: no staff space ({est})", flush=True)
            continue
        cls = None
        cf = None
        if a.cache:
            os.makedirs(a.cache, exist_ok=True)
            cf = os.path.join(a.cache, sha256(img)[:24] + "-" + det_sha[:12] + ".npz")
            if os.path.exists(cf):
                cls = np.load(cf)["cls"]
        if cls is None:
            if det is None:
                det = load_model(a.det, fine=True)
            cls = D.predict_dev(det, gray)
            if cf:
                np.savez_compressed(cf, cls=cls)
        staff = cls == 1
        sp = D.refine_sp(staff, staffspace.estimate(gray)[0] or 20.0)
        found = D.find_staves(staff, sp)
        ink = gray < 128
        music = (cls > 0) & (cls != TEXT)
        entry = {"image": img, "sp": round(float(sp), 2), "ink": round(float(music.mean()), 5),
                 "empty": not found,
                 "layout_systems": layout_systems(os.path.splitext(img)[0] + ".layout.json")}
        top = int(min(s[4] for s in found) - 3 * sp) if found else gray.shape[0]
        entry["title_ink"] = round(float((cls[:max(0, top)] == TEXT).mean()) if top > 0 else 0.0, 5)
        staves = []
        for st in found:
            info = {"y": round(st[4], 1), "x0": int(st[0]), "x1": int(st[1])}
            if model is not None:
                maps, grey = D.strip(cls, gray, st, sp, K=32)
                xin = strip_input(maps, grey, mode_in)[:, :, :D.MAX_W]
                r = read_strip(model, xin, "cpu", prefix=prefix)
                toks = [T.VOCAB[i] for i in r["ids"]]
                _c, _k, time, _b = T.parse(toks)
                clef, key, rb = staff_bars(r)
                notes = sum(1 for bar, *_ in rb for ev in bar if ev["kind"] == "note")
                info.update({"clef": CLEF_CODE.get(clef), "key": key, "time": time,
                             "bars": len(rb), "notes": notes,
                             "conf": round(min([float(x[1]) for x in rb] or [0.0]), 4)})
            staves.append(info)
        entry["staves"] = staves
        group(entry, found, ink, cls, sp)
        systems, sb = entry["systems"], entry["system_bars"]
        pages.append(entry)
        print(f"{img}: {len(found)} staves, systems {[len(s) for s in systems]}, "
              f"bars {sb}", flush=True)
    out = {"version": 1, "detector": os.path.basename(a.det), "detector_sha256": det_sha,
           "pages": pages}
    if model is not None:
        out.update({"model": os.path.basename(os.path.dirname(a.model)) + "/"
                    + os.path.basename(a.model), "model_sha256": sha256(a.model)})
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
