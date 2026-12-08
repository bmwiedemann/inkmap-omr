#!/usr/bin/env python3
"""E11a real-scan benchmark: score the UNet detector on the REAL edition scans
without hand labels.

Anchor: homr writes an approximate image position (`<!-- imgpos: x, y -->`)
for every note it reads.  In bars where a homr reading equals the checked
truth (`readings[name] == checked` in the corpus), every position is a
confirmed note or rest with known pitch; x is accurate to a fraction of a
staff space, y only to ~1-2 staff spaces (measured on NBA and Rösler).  So:

* notehead / rest recall: the bar's confirmed notes (rests) are aligned
  left-to-right to the predicted notehead (rest) components in the bar box
  (monotone DP after the best per-bar x shift within ±1.5 sp, pairs <=
  3 sp apart in x; see align_shift()).  homr's x scatters per note by up
  to ~3 sp (anchors seen in empty space between the heads), so the
  tolerance is loose; order and count carry the match.  Chord notes
  share one component.
* notehead precision: predicted notehead components inside the bar's box
  (x from the first to last position ± 2.5 sp, y = the staff band) that match
  no confirmed note.
* accidental recall: an accidental the spelled pitch REQUIRES (alter differs
  from the key signature or from an earlier note of the same step+octave in
  the bar) is found when predicted accidental ink lies 0.3-4 sp left of
  the matched notehead (±1.5 sp in y); unmatched notes fall back to homr's
  x (-0.5..4 sp, ±2.5 sp), within 2.5 sp in y.  Unexplained accidental components in the
  bar box are reported (courtesy accidentals make them not strictly wrong).

One prediction per homr input page (the voice's staff-stack PNG), whole-page
tiled inference with staff-space normalization (detector.predict).

Usage: check_real.py [--model PATH] [--mvts 1,5,12,23] [--pages-per-src N]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from .detector_train import WORK, HEAD_CLASSES  # noqa: E402
from .detector import DEFAULT_MODEL, load_model, predict  # noqa: E402
from . import staffspace  # noqa: E402

STEP_FIFTHS = "FCGDAEB"            # order sharps are added in


def key_alter(fifths, step):
    """Alteration the key signature gives a step."""
    if fifths > 0:
        return 1 if STEP_FIFTHS.index(step) < fifths else 0
    if fifths < 0:
        return -1 if STEP_FIFTHS[::-1].index(step) < -fifths else 0
    return 0


def parse_measures(xml_path):
    """[[note dict, ...] per measure] with x, y, rest, step, alter, octave,
    chord, fifths (running key)."""
    text = open(xml_path, encoding="utf-8").read()
    fifths = 0
    out = []
    for mm in re.findall(r"<measure\b.*?</measure>", text, re.S):
        k = re.findall(r"<fifths>(-?\d+)</fifths>", mm)
        if k:
            fifths = int(k[-1])
        notes = []
        for n in re.findall(r"<note>.*?</note>", mm, re.S):
            p = re.search(r"imgpos: (\d+), (\d+)", n)
            if not p:
                continue
            vo = re.search(r"<voice>(\d+)</voice>", n)
            d = {"x": int(p[1]), "y": int(p[2]), "rest": "<rest" in n,
                 "chord": "<chord" in n, "fifths": fifths,
                 "voice": int(vo[1]) if vo else 1}
            if not d["rest"]:
                st = re.search(r"<step>([A-G])</step>", n)
                al = re.search(r"<alter>(-?\d+)</alter>", n)
                oc = re.search(r"<octave>(-?\d+)</octave>", n)
                d.update(step=st[1] if st else "C",
                         alter=int(al[1]) if al else 0,
                         octave=int(oc[1]) if oc else 4)
            notes.append(d)
        out.append(notes)
    return out


def required_accidentals(notes, tied_in=None):
    """Mark each note with need_acc: its alter differs from the key or from
    the last note of the same step+octave earlier in the bar.  tied_in:
    (step, octave, alter) of a note tied over the barline into this bar --
    the first note of that pitch keeps the alteration without a new sign."""
    state = {}
    first = True
    for d in notes:
        if d["rest"]:
            continue
        if first and tied_in and (d["step"], d["octave"]) == tied_in[:2]:
            state[(d["step"], d["octave"])] = tied_in[2]
        first = False
        cur = state.get((d["step"], d["octave"]),
                        key_alter(d["fifths"], d["step"]))
        d["need_acc"] = d["alter"] != cur
        state[(d["step"], d["octave"])] = d["alter"]


def align_shift(xs, cx, sp, max_shift=1.5, step=0.25, **kw):
    """align() under the best per-bar x shift of the anchors: homr's
    positions drift by up to ~2 sp for whole bars (seen on BGA2), so a
    single shift per bar is fitted before the tight alignment."""
    best = (None, {})
    for sh in np.arange(-max_shift, max_shift + 1e-9, step):
        m, cost = align([x + sh * sp for x in xs], cx, sp, cost=True, **kw)
        if best[0] is None or cost < best[0]:
            best = (cost, m)
    return best[1]


def align(xs, cx, sp, max_dx=3.0, skip=3.0, cost=False):
    """Monotone left-to-right alignment of anchor x positions `xs` (sorted)
    to component x centres `cx` (sorted): DP minimizing sum |dx|/sp, with a
    skip cost for an unmatched anchor or component and no pair farther than
    max_dx sp.  homr's x is offset from the head by up to ~1 sp, and its y
    sometimes lands on a trill or fermata, so nearest-neighbour matching
    undercounts; order and count are reliable (the reading equals truth).
    Returns {anchor index: component index}."""
    n, m = len(xs), len(cx)
    INF = 1e9
    D = np.full((n + 1, m + 1), INF)
    D[0, :] = np.arange(m + 1) * skip
    D[:, 0] = np.arange(n + 1) * skip
    B = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(xs[i - 1] - cx[j - 1]) / sp
            best, bk = D[i - 1, j] + skip, 1
            if D[i, j - 1] + skip < best:
                best, bk = D[i, j - 1] + skip, 2
            if d <= max_dx and D[i - 1, j - 1] + d < best:
                best, bk = D[i - 1, j - 1] + d, 0
            D[i, j], B[i, j] = best, bk
    out = {}
    i, j = n, m
    while i > 0 and j > 0:
        if B[i, j] == 0:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif B[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return (out, D[n, m]) if cost else out


def components(mask, min_area):
    n, _lab, st, cen = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]
    return cen[keep], st[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mvts", default="1,5,12,23",
                    help="movements (default: the plan's heldout split)")
    ap.add_argument("--pages-per-src", type=int, default=0,
                    help="cap on scored pages per edition (0 = all)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overlays", type=int, default=6,
                    help="write this many annotated page crops")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    out_dir = a.out or os.path.dirname(a.model)
    model = load_model(a.model)

    # (page png, src) -> list of (notes of one confirmed bar)
    jobs = defaultdict(list)
    n_bars = defaultdict(int)
    for mvt in [int(x) for x in a.mvts.split(",")]:
        mdir = WORK if mvt == 1 else os.path.join(WORK, "mvt", str(mvt))
        for voice in "SATB":
            cf = os.path.join(WORK, "corpus", f"mvt-{mvt}", f"{voice}.jsonl")
            mf = os.path.join(mdir, "merged", f"{voice}.json")
            if not (os.path.exists(cf) and os.path.exists(mf)):
                continue
            maps = json.load(open(mf))["maps"]
            meas = {}
            for line in open(cf):
                b = json.loads(line)
                if not b.get("checked") or b["checked"] == "R":
                    continue
                for name, rd in b["readings"].items():
                    if "-homr-" not in name or rd != b["checked"]:
                        continue
                    src = name.split("-")[0]
                    if src not in meas:
                        meas[src] = []
                        for f in sorted(glob.glob(
                                f"{mdir}/omr/homr/{src}/{voice}-*.musicxml")):
                            png = f[:-9] + ".png"
                            meas[src] += [(png, m) for m in parse_measures(f)]
                    idx = maps.get(name, [None] * b["bar"])[b["bar"] - 1]
                    if idx is None or idx >= len(meas[src]):
                        continue
                    png, notes = meas[src][idx]
                    if not notes:
                        continue
                    required_accidentals(notes)
                    jobs[(png, src)].append(
                        {"mvt": mvt, "voice": voice, "bar": b["bar"],
                         "notes": notes})
                    n_bars[src] += 1
    print("confirmed bars per edition:", dict(n_bars), flush=True)
    if a.pages_per_src:
        per = defaultdict(int)
        keep = {}
        for k in sorted(jobs):
            if per[k[1]] < a.pages_per_src:
                keep[k] = jobs[k]
                per[k[1]] += 1
        jobs = keep

    S = defaultdict(lambda: defaultdict(int))
    t0 = time.time()
    n_ov = 0
    for (png, src), bars in sorted(jobs.items()):
        im = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        sp, _t = staffspace.estimate(im)
        sp = sp or 20.0
        pred = predict(model, im, norm=True)
        ink = im < 200
        min_area = 0.15 * sp * sp
        nh_c, _ = components(np.isin(pred, HEAD_CLASSES) & ink, min_area)
        rs_c, _ = components((pred == 5) & ink, min_area)
        ac_c, _ = components((pred == 4) & ink, 0.05 * sp * sp)
        s = S[src]
        ov = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if n_ov < a.overlays \
            else None
        for bar in bars:
            notes = bar["notes"]
            xs = [d["x"] for d in notes]
            ys = sorted(d["y"] for d in notes)
            ymed = ys[len(ys) // 2]
            bx0, bx1 = min(xs) - 2.5 * sp, max(xs) + 2.5 * sp
            by0, by1 = ymed - 4.5 * sp, ymed + 4.5 * sp
            inbox = lambda c: (c[:, 0] >= bx0) & (c[:, 0] <= bx1) & \
                (c[:, 1] >= by0) & (c[:, 1] <= by1)
            used = set()
            for key, cand, sel in (("notehead", nh_c,
                                    lambda d: not d["rest"]),
                                   ("rest", rs_c, lambda d: d["rest"])):
                group = [d for d in notes if sel(d)]
                # chord notes share one x: align x-groups, not notes
                gx = []
                for d in group:
                    if d["chord"] and gx:
                        gx[-1][1].append(d)
                    else:
                        gx.append([d["x"], [d]])
                gx.sort(key=lambda g: g[0])
                ci = np.flatnonzero(inbox(cand)) if len(cand) else []
                ci = sorted(ci, key=lambda i: cand[i, 0])
                amap = align_shift([g[0] for g in gx],
                             [cand[i, 0] for i in ci], sp)
                for gi, (x, ds) in enumerate(gx):
                    s[f"{key}_n"] += len(ds)
                    if gi in amap:
                        s[f"{key}_tp"] += len(ds)
                        if key == "notehead":
                            c = int(ci[amap[gi]])
                            used.add(c)
                            for d in ds:          # the matched head's centre
                                d["hx"], d["hy"] = cand[c]
                    elif ov is not None:
                        for d in ds:
                            cv2.circle(ov, (d["x"], d["y"]), int(sp),
                                       (0, 0, 255), 2)
            for d in notes:
                if not d["rest"] and d.get("need_acc"):
                    s["acc_n"] += 1
                    found = False
                    # search left of the MATCHED notehead when there is one
                    # (homr's x often points one note early); else homr's x
                    if "hx" in d:
                        x, y, lo_, hi_, ytol = d["hx"], d["hy"], 0.3, 4.0, 1.5
                    else:
                        x, y, lo_, hi_, ytol = d["x"], d["y"], -0.5, 4.0, 2.5
                    if len(ac_c):
                        dx = x - ac_c[:, 0]
                        dy = np.abs(ac_c[:, 1] - y)
                        found = bool(((dx >= lo_ * sp) & (dx <= hi_ * sp)
                                      & (dy <= ytol * sp)).any())
                    s["acc_tp"] += found
                    if not found and ov is not None:
                        cv2.rectangle(ov, (int(x - hi_ * sp),
                                           int(y - ytol * sp)),
                                      (int(x - lo_ * sp), int(y + ytol * sp)),
                                      (255, 0, 255), 2)
            if len(nh_c):
                ib = np.flatnonzero(inbox(nh_c))
                s["notehead_pred"] += len(ib)
                s["notehead_fp"] += len([i for i in ib if i not in used])
                if ov is not None:
                    for i in ib:
                        if i not in used:
                            cv2.drawMarker(ov, tuple(int(v) for v in nh_c[i]),
                                           (0, 140, 255), cv2.MARKER_TILTED_CROSS,
                                           int(sp), 2)
            if len(ac_c):
                s["acc_pred_in_bars"] += int(inbox(ac_c).sum())
            s["bars"] += 1
        if ov is not None:
            ov[(pred == 2) & ink] = (0, 0, 200)
            ov[(pred == 4) & ink] = (200, 0, 0)
            ov[(pred == 5) & ink] = (0, 150, 0)
            p = os.path.join(out_dir, "real_overlays",
                             f"m{bars[0]['mvt']}-{src}-"
                             f"{os.path.basename(png)}")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            cv2.imwrite(p, ov)
            n_ov += 1
        print(f"  {src} {os.path.basename(png)}: {len(bars)} bars "
              f"({time.time() - t0:.0f}s)", flush=True)

    def r(tp, n):
        return round(tp / n, 3) if n else None
    rows = {}
    lines = ["# E11a real-scan report", "",
             f"Model `{a.model}`, movements {a.mvts}. Anchors: homr note "
             "positions in bars where that homr reading equals the checked "
             "truth. Notehead/rest recall: monotone left-to-right alignment "
             "of the bar's notes to predicted components (best per-bar x shift "
             "within ±1.5 sp, then <= 3 sp per pair). Notehead precision: components in "
             "the bar box matching no confirmed note. Accidental recall: "
             "required accidentals (spelled pitch vs key and bar) with "
             "predicted accidental ink 0.3-4 sp left of the matched notehead.", "",
             "| edition | bars | notehead R | notehead P | rest R | "
             "accidental R (n) | acc. comps / required |",
             "|---|---|---|---|---|---|---|"]
    tot = defaultdict(int)
    for src, s in sorted(S.items()):
        for k, v in s.items():
            tot[k] += v
    for src, s in sorted(S.items()) + [("ALL", tot)]:
        row = {"bars": s["bars"],
               "notehead_R": r(s["notehead_tp"], s["notehead_n"]),
               "notehead_P": r(s["notehead_pred"] - s["notehead_fp"],
                               s["notehead_pred"]),
               "rest_R": r(s["rest_tp"], s["rest_n"]),
               "acc_R": r(s["acc_tp"], s["acc_n"]), "acc_n": s["acc_n"],
               "acc_ratio": r(s["acc_pred_in_bars"], s["acc_n"]),
               "raw": dict(s)}
        rows[src] = row
        lines.append(f"| {src} | {row['bars']} | {row['notehead_R']} | "
                     f"{row['notehead_P']} | {row['rest_R']} | "
                     f"{row['acc_R']} ({row['acc_n']}) | {row['acc_ratio']} |")
    with open(os.path.join(out_dir, "real_report.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(out_dir, "real_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
