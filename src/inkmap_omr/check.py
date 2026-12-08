#!/usr/bin/env python3
"""E11a homr checker: flag homr bar readings that disagree with what the
UNet detector sees on the page.

For every homr reading of every bar, the bar's notes (homr `imgpos`, spelled
pitch) are compared with the detector's components inside the bar:

* missed_note   a detected notehead no homr note aligns to (homr missed it)
* phantom_note  a homr note with no detected head (wrong/extra note)
* missing_acc   homr's spelled pitch REQUIRES an accidental (vs key and
                earlier notes of the bar) but none is detected left of the
                matched head -> homr's pitch is probably wrong
* unread_acc    an accidental is detected left of a matched head whose homr
                pitch needs none -> homr dropped an accidental (or the print
                has a courtesy accidental)
* pitch_step /  the matched head's staff position (steps above the bottom
  pitch_clef    line of the detected staff) disagrees with homr's diatonic
                pitch by 1 step / by more (clef or octave misread), relative
                to the usual offset of that edition+voice (the clef)

Bar extent: the detected barlines (tall thin `structure` components) that
enclose the bar's anchors; without a barline on a side, 3 sp beyond the
outermost anchor.  Matching reuses check_real.align_shift (homr's x
scatters up to ~3 sp per note).

Validation (bars with checked truth): a homr bar reading is WRONG when it
differs from the checked bar; the report gives how well flags predict that.

Usage: check.py [--model PATH] [--mvts 1,5,12,23] [--out DIR]
         validation against the corpus' checked bars; output
         <out>/homr_check.jsonl, <out>/homr_check.md
       check.py --mdir WORK/mvt/NR [--mvt NR] [--out DIR]
         production: flags for one movement -> MDIR/check/<reading>.flags.json
         (mvt_pipeline.sh / pipeline.sh step `check`; merge.py --checker=DIR
         drops flagged bar readings from the vote)
       check.py --manifest FILE --out FILE
         generic mode (omr-service): any page images, nothing of the BWV
         layout.  Manifest (image paths relative to its directory; one bar
         = the notes of ONE staff in one bar in the engine's order, chord
         members after their main note, voices by "voice"; x/y = notehead
         position in pixels of that image, null allowed for rests; clef =
         sign + line + optional octave shift, e.g. G2, F4, C3, G2-8; key =
         sharps (+) / flats (-); dur in quarters; alter = sounding):
           {"version": 1, "pages": [{"image": "page/p001.png", "bars": [
             {"id": "...", "clef": "F4", "key": -2, "notes": [
               {"x": 2161, "y": 1200, "step": "F", "alter": 0, "octave": 3,
                "dur": "1", "voice": "6", "chord": false, "rest": false,
                "tie": false}]}]}]}
         Result (deterministic): {"version": 1, "model": ..., "calibration":
         "bwv248", "limits": [what is never verified], "pages": [detector
         statistics per image], "bars": {id:
           {"checked": bool, "flags": [kinds], "flag_pos": [{"flag", "x",
            "y"}], "risk": float | null, "review": [{"reason", "x", "y"}],
            "not_checked": ["<check>: <why>"]}}}
         checked false (risk null) = nothing meaningful could be checked;
         not_checked lists the checks that were not possible in the bar.
       check.py --manifest FILE --out FILE --photo [--model V5.pt]
         (a bare model file name is looked up in WORK/synth/model)
         the same for phone photos (opt-in, not a default; R6, 2 Dec 2026):
         a column's own staff lines are kept up to PHOTO_TILT_TOL sp from
         the bar's (a tilted or curled staff), and a head component of two
         heads a second apart (side by side, offset) is split in two.  The
         result then carries "options": ["photo"].  --model may name a
         labels-v5 detector (e.g. unet_det_N_v9gen2.pt, the reader's), seen
         through the 17 v4 classes.  Taizé photos, 80 songs: notes paired
         with a head 70 % (L+M) -> see big-digitization-log.md (R6).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from fractions import Fraction

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from .detector_train import WORK, HEAD_CLASSES  # noqa: E402
from .detector import checker_model, load_model, predict  # noqa: E402
from .check_real import (parse_measures, required_accidentals,  # noqa
                           align, align_shift, components, key_alter)
from . import staffspace  # noqa: E402
from . import paths  # noqa: E402

KINDS = ("rhythm", "tie", "missed_note", "phantom_note", "missing_acc", "unread_acc",
         "pitch_step", "pitch_clef", "pitch_odd", "carried_acc", "key")
# the validated recommended set (heldout 1/5/12/23: P 0.77, R 0.70, 1.3 %
# of correct bar readings flagged); the others are diagnostics
RECOMMENDED = ("key", "pitch_clef", "missing_acc")


def barlines(pred, ink, sp):
    """x centre, y top, y bottom of tall thin structure components."""
    n, _lab, st, cen = cv2.connectedComponentsWithStats(
        ((pred == 10) & ink).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if h >= 3.5 * sp and w <= 0.8 * sp:
            out.append((cen[i][0], y, y + h))
    return out


def staff_bottom(staff, x0, x1, ymed, sp):
    """y of the bottom line of the 5-line staff around ymed in columns
    x0..x1, from the detector's staff mask (row profile peaks spaced one
    staff space apart), or None."""
    lines = staff_lines(staff, x0, x1, ymed, sp)
    return None if lines is None else lines[-1]


def staff_lines(staff, x0, x1, ymed, sp):
    """y of the five lines (top to bottom) of the staff around ymed in
    columns x0..x1, or None (see staff_bottom)."""
    h, w = staff.shape
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    y0, y1 = max(0, int(ymed - 7 * sp)), min(h, int(ymed + 7 * sp))
    if x1 - x0 < sp or y1 - y0 < 5 * sp:
        return None
    prof = staff[y0:y1, x0:x1].sum(1).astype(np.float64)
    prof = np.convolve(prof, [0.25, 0.5, 0.25], mode="same")
    thr = 0.3 * prof.max() if prof.max() > 0 else 1
    pk = [y for y in range(1, len(prof) - 1)
          if prof[y] >= thr and prof[y] >= prof[y - 1]
          and prof[y] > prof[y + 1]]
    best = None
    for i, top in enumerate(pk):
        lines, cur = [top], top
        for _k in range(4):
            nxt = [y for y in pk if 0.75 * sp <= y - cur <= 1.25 * sp]
            if not nxt:
                break
            cur = min(nxt, key=lambda y: abs(y - cur - sp))
            lines.append(cur)
        if len(lines) == 5:
            score = sum(prof[y] for y in lines) - \
                abs((lines[2] + y0) - ymed)       # prefer the staff at ymed
            if best is None or score > best[0]:
                best = (score, lines)
    return None if best is None else [y + y0 for y in best[1]]


STEPS = "CDEFGAB"


def diatonic(d):
    return d["octave"] * 7 + STEPS.index(d["step"])


SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = "C C# D D# E F F# G G# A A# B".split()


def per_note_reading(notes, reading):
    """homr's bar reading re-spelled under the OLD accidental convention
    (BGA: an accidental applies only to the note it stands before): a note
    without a detected printed accidental gets the key signature's
    alteration instead of homr's bar-carried one.  None when the reading's
    tokens do not line up 1:1 with the notes, or a head was not matched."""
    toks = reading.split()
    if len(toks) != len(notes) or any(d["chord"] for d in notes):
        return None
    out = []
    for d, t in zip(notes, toks):
        if d["rest"]:
            out.append(t)
            continue
        if "printed" not in d:
            return None
        alter = d["alter"] if d["printed"] else key_alter(d["fifths"],
                                                          d["step"])
        # the corpus reading is clef/octave-normalized, so shift ITS pitch
        # by the change of alteration instead of re-spelling homr's XML
        nm, rest = t.split("/", 1)
        tie = "~" if nm.endswith("~") else ""
        m = re.fullmatch(r"([A-G]#?)(-?\d)", nm.rstrip("~"))
        if not m:
            return None
        midi = NAMES.index(m[1]) + 12 * (int(m[2]) + 1) + alter - d["alter"]
        out.append(f"{NAMES[midi % 12]}{midi // 12 - 1}{tie}/{rest}")
    return " ".join(out)


def check_bar(notes, sp, nh_c, ac_c, bls, staff=None, P=None, bounds=None):
    """List of (kind, x, y) disagreements for one bar reading.
    bounds: (left, right) barline x from assign_bounds (left None for a
    system's first bar); else the bar extent comes from homr's x."""
    xs = [d["x"] for d in notes]
    ys = sorted(d["y"] for d in notes)
    ymed = ys[len(ys) // 2]
    # bar extent from the enclosing barlines of this staff
    row = [b[0] for b in bls if b[1] - 1.5 * sp <= ymed <= b[2] + 1.5 * sp]
    # the enclosing barlines are found from the SECOND anchor from each end:
    # homr's x for the first note sometimes lies left of the barline, and
    # the previous barline then took in the previous bar's last heads
    sx_ = sorted(xs)
    lo_ref = sx_[1] if len(sx_) > 2 else sx_[0]
    hi_ref = sx_[-2] if len(sx_) > 2 else sx_[-1]
    left = [x for x in row if x < lo_ref + 0.5 * sp]
    right = [x for x in row if x > hi_ref - 0.5 * sp]
    bx0 = max(left) if left and max(left) > min(xs) - 12 * sp \
        else min(xs) - 3 * sp
    bx1 = min(right) if right and min(right) < max(xs) + 12 * sp \
        else max(xs) + 3 * sp
    if bounds is not None:
        if bounds[0] is not None:
            bx0 = bounds[0]
        bx1 = bounds[1]
    by0, by1 = ymed - 4.5 * sp, ymed + 4.5 * sp
    inbox = lambda c: (c[:, 0] > bx0 + 0.3 * sp) & (c[:, 0] < bx1 - 0.3 * sp) \
        & (c[:, 1] >= by0) & (c[:, 1] <= by1)
    flags = []
    heads = [d for d in notes if not d["rest"]]
    gx = []
    for d in heads:                       # chord notes share one x-group
        if d["chord"] and gx:
            gx[-1][1].append(d)
        else:
            gx.append([d["x"], [d]])
    # keep homr's note order (the musical order, reliable when the reading
    # is right): sorting the anchors by their scattered x swapped adjacent
    # notes (Nr 21 S 63: anchors 1165, 1153) and broke beam groups there
    ci = sorted(np.flatnonzero(inbox(nh_c)) if len(nh_c) else [],
                key=lambda i: nh_c[i, 0])
    amap = align_shift([g[0] for g in gx], [nh_c[i, 0] for i in ci], sp)
    # homr's note order and count are reliable, its x is not (BGA Nr. 30 T
    # bar 1: anchors 1-3 sp off and out of order -> the shift alignment
    # paired every note with its neighbour's head and every check fired on
    # a correct reading): as many heads in the bar as homr has note groups
    # -> pair them in order, when no pair is implausibly far apart
    if len(gx) >= 2 and len(ci) == len(gx) and len(amap) < len(gx) and \
            max(abs(g[0] - nh_c[c, 0]) for g, c in zip(gx, ci)) \
            <= ORDER_MAX_DX * sp:
        amap = {k: k for k in range(len(gx))}
    used = set()
    for gi, (x, ds) in enumerate(gx):
        if gi in amap:
            c = ci[amap[gi]]
            used.add(c)
            # chord: each note gets its own head component at this x (the
            # nearest to homr's y); before, all took the group's one head,
            # so a second chord head (Sibley 1 S 149's blob) went unchecked
            col = [c_ for c_ in ci if abs(nh_c[c_, 0] - nh_c[c, 0])
                   < 1.0 * sp] if len(ds) > 1 else [c]
            for d in ds:
                c_ = min(col, key=lambda k: abs(nh_c[k, 1] - d["y"]))
                if abs(nh_c[c_, 1] - d["y"]) > 1.5 * sp:
                    c_ = c
                used.add(c_)
                d["hx"], d["hy"] = nh_c[c_]
                d["hc"] = c_
        else:
            flags += [("phantom_note", d["x"], d["y"]) for d in ds]
    flags += [("missed_note", float(nh_c[c, 0]), float(nh_c[c, 1]))
              for c in ci if c not in used]
    for d in heads:
        if "hx" not in d:
            continue
        seen = False
        if len(ac_c):
            dx = d["hx"] - ac_c[:, 0]
            dy = np.abs(ac_c[:, 1] - d["hy"])
            # an accidental belongs to the NEAREST head on its right
            near = (dx >= 0.3 * sp) & (dx <= 3.0 * sp) & (dy <= 1.0 * sp)
            seen = bool(near.any())
            core = (dx >= 0.5 * sp) & (dx <= 2.6 * sp) & (dy <= 0.7 * sp)
            wide = (dx >= 0.1 * sp) & (dx <= 3.5 * sp) & (dy <= 1.3 * sp)
            if wide.any() and not core.any():
                d.setdefault("why", []).append("acc_amb")
        d["printed"] = seen
        if not seen and d["alter"] != key_alter(d["fifths"], d["step"]) \
                and not d.get("need_acc"):
            # homr's alteration is carried from an earlier printed one in the
            # bar: right under the modern rule, wrong under the old
            # one-note rule BGA mostly (not always) follows
            flags.append(("carried_acc", d["hx"], d["hy"]))
        if d.get("need_acc") and not seen:
            flags.append(("missing_acc", d["hx"], d["hy"]))
        elif seen and not d.get("need_acc"):
            flags.append(("unread_acc", d["hx"], d["hy"]))
    # staff position of every matched head: offset = homr diatonic - steps
    # above the bottom line; constant per edition+voice (the clef)
    offsets = []
    if staff is not None:
        yb = staff_bottom(staff, bx0, bx1, ymed, sp)
        if yb is not None:
            for d in heads:
                if "hx" in d:
                    posf = (yb - d["hy"]) / (sp / 2)
                    d["posf"] = posf
                    offsets.append((diatonic(d), posf, d["hx"], d["hy"]))
                    if P is not None and not 0.5 < posf < 7.5:
                        # ledger marks for heads at/beyond the staff edge;
                        # judged against homr's pitch once the clef offset
                        # is known (run_checks)
                        d["ledger"] = ledger_marks(P, d["hc"], sp)
    if P is not None:
        flags += rhythm_flags(heads, P, sp)
    return flags, offsets


def _line_out(P, hc, sp, y0, y1, gap):
    """A horizontal ink run (>= 0.25 sp) leaving head hc's box to the left
    or right in some row y0..y1; it may start up to `gap` px out."""
    ink = P["ink"]
    h, w = ink.shape
    x, _y, bw, _bh, _a = P["head_st"][hc]
    cx = P["head_c"][hc][0]
    x0 = int(max(x, cx - 0.8 * sp))          # head box, clipped (a ledger
    x1 = int(min(x + bw, cx + 0.8 * sp))     # stub labelled `head`)
    need = max(2, int(round(0.25 * sp)))
    ext = int(round(0.9 * sp))
    for yy in range(max(0, int(y0)), min(h, int(y1) + 1)):
        row = ink[yy]
        for seg in (row[max(0, x0 - ext):x0 + 2][::-1],
                    row[max(0, x1 - 2):min(w, x1 + ext)]):
            on = np.flatnonzero(seg[:gap + 1])
            if not len(on):
                continue
            rest = seg[on[0]:]
            run = np.argmin(rest) if not rest.all() else len(rest)
            if run >= need:
                return True
    return False


def ledger_marks(P, hc, sp):
    """(through, near) for head hc: a ledger/staff line crosses the head's
    middle (a head ON a ledger line), resp. one touches or runs just clear
    of the head box (any head beyond the staff: Sibley sets them loosely, a
    D4 hangs 0.35 sp clear of the bottom line; the 1 S 149 blob sits 0.63
    sp clear of the top line).  At the oval's top/bottom rows the head is
    narrower than its box, hence the start gap; a stem alone is too short."""
    _x, by, _w, bh, _a = P["head_st"][hc]
    through = _line_out(P, hc, sp, by + 0.3 * bh, by + 0.7 * bh,
                        2 + int(round(0.1 * sp)))
    near = through or _line_out(P, hc, sp, by - LEDGER_BAND * sp,
                                by + bh + LEDGER_BAND * sp,
                                2 + int(round(0.35 * sp)))
    return through, near


def ledger_missing(pos, through, near):
    """homr's staff position pos (steps above the bottom line) needs a
    ledger line the image does not show: ON a ledger (even pos <= -2 or
    >= 10) without a line through the head, or in a space beyond the first
    ledger without one nearby.  Sibley 1 S 154 / A 59: homr's C4 hangs
    below the staff with no ledger = a D4; 1 S 149: a blob read as A5."""
    if pos % 2 == 0 and (pos <= -2 or pos >= 10):
        return not through
    if pos <= -3 or pos >= 11:
        return not near
    return False


LEDGER_BAND = 0.45      # sp beyond the head box searched for a near line


ORDER_MAX_DX = 10.0     # sp: order pairing only when anchors are this close
#                         (Nr. 30 T bar 1: homr squeezes the bar, last anchor
#                         9 sp left of its head)


# min hole ratio for a `hollow` head: Sibley's specked filled heads the net
# calls hollow reach <= 0.06, printed hollow heads mostly >= 0.12 (26 Nov,
# heldout 1/5/12/23); 0.07-0.12 -> hollow_amb review flag
HOLE_MIN = 0.07
HEAD_CONF_MIN = 0.75    # below: head_lowconf review flag
POS_AMB = 0.35          # staff-position residual (steps) above: pos_amb


def page_masks(pred, ink, sp, cm=None):
    """Per-page detector components for the note and rhythm checks:
    heads (centres, boxes, hollow?), stems, beam/flag mask, dots, ties."""
    hm = np.isin(pred, HEAD_CLASSES) & ink
    n, lab, st, cen = cv2.connectedComponentsWithStats(hm.astype(np.uint8), 8)
    keep = [i for i in range(1, n) if st[i, 4] >= 0.15 * sp * sp]
    hol = np.bincount(lab.ravel(), weights=((pred == 16) & ink).ravel(),
                      minlength=n)
    tot = np.maximum(st[:, 4], 1)
    # hole ratio: paper share inside the hole-filled head outline.  Sibley's
    # binarized filled heads carry white specks the net calls `hollow`
    # (filled 8ths/16ths then read as halves/wholes); a printed hollow head
    # has a real interior hole
    hole = np.zeros(len(keep))
    for j, i in enumerate(keep):
        x, y, w, h, _a = st[i]
        m = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        m = np.pad(m, 1)
        ff = m.copy()
        cv2.floodFill(ff, None, (0, 0), 1)
        filled = (m | (1 - ff)).astype(bool)[1:-1, 1:-1]
        hole[j] = (filled & ~ink[y:y + h, x:x + w]).sum() / max(1, filled.sum())
    # mean softmax confidence of the winning class over each head (cm: the
    # predict(conf=True) map, 0-255); 1.0 when no map is given
    hconf = np.ones(len(keep))
    if cm is not None:
        cs = np.bincount(lab.ravel(), weights=cm.ravel().astype(np.float64),
                         minlength=n)
        hconf = (cs / tot / 255.0)[keep]
    P = {"head_c": cen[keep], "head_st": st[keep],
         "hollow_frac": (hol / tot)[keep], "head_conf": hconf,
         "hollow_net": (hol / tot)[keep] > 0.5, "hole": hole, "ink": ink,
         "head_lab": lab, "head_ids": np.array(keep, int)}
    P["hollow"] = P["hollow_net"] & (hole >= HOLE_MIN)

    def comps(mask, min_area):
        n_, _l, st_, cen_ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8)
        k = [i for i in range(1, n_) if st_[i, 4] >= min_area]
        return cen_[k], st_[k]
    # staff lines crossing a stem are labelled `staff` and cut it into
    # pieces shorter than the 1.5 sp minimum (Sibley/BGA): close the stem
    # mask vertically over such gaps first
    stem = ((pred == 3) & ink).astype(np.uint8)
    k = max(3, int(0.6 * sp))
    stem = cv2.morphologyEx(stem, cv2.MORPH_CLOSE,
                            np.ones((k, 1), np.uint8))
    _c, P["stem_st"] = comps(stem > 0, 0.1 * sp * sp)
    P["stem_st"] = P["stem_st"][P["stem_st"][:, 3] >= 1.5 * sp] \
        if len(P["stem_st"]) else P["stem_st"]
    P["beam"] = (np.isin(pred, (13, 14)) & ink)
    P["beam_only"] = (pred == 13) & ink
    P["flag"] = (pred == 14) & ink
    P["dot_c"], P["dot_st"] = comps((pred == 6) & ink, 0.02 * sp * sp)
    _c, P["tie_st"] = comps((pred == 15) & ink, 0.1 * sp * sp)
    _c, P["slur_st"] = comps((pred == 12) & ink, 0.1 * sp * sp)
    # arcs = tie | slur in ONE mask: real ties come out partly as each class
    # and would split into pieces that reach neither head
    _c, P["arc_st"] = comps(np.isin(pred, (12, 15)) & ink, 0.1 * sp * sp)
    return P


def _runs(profile, sp):
    """Number of runs >= 0.2 sp in a boolean profile (gaps <= 0.15 sp
    bridged)."""
    runs, cur, gap = 0, 0, 0
    for v in list(profile) + [False] * int(sp):
        if v:
            cur += 1 + gap if cur else 1
            gap = 0
        elif cur:
            gap += 1
            if gap > 0.15 * sp:
                runs += cur >= 0.2 * sp
                cur, gap = 0, 0
    return runs


def find_stem(P, i, sp):
    """The stem attached to head i: an up-stem starts at the head's right
    edge and ends near the head centre, a down-stem starts at its left edge
    (a wider window picked the neighbour's stem, with its flag or beam)."""
    x, y, w, h, _a = P["head_st"][i]
    cy = P["head_c"][i][1]
    best = None
    for sx, sy, sw, sh, _a2 in P["stem_st"]:
        scx = sx + sw / 2
        up = (x + w - 0.45 * sp <= scx <= x + w + 0.25 * sp
              and cy - 0.8 * sp <= sy + sh <= cy + 1.0 * sp
              and sy < y - 0.5 * sp)
        down = (x - 0.25 * sp <= scx <= x + 0.45 * sp
                and cy - 1.0 * sp <= sy <= cy + 0.8 * sp
                and sy + sh > y + h + 0.5 * sp)
        if (up or down) and (best is None or sh > best[3]):
            best = (sx, sy, sw, sh, up)
    if best is None and VIRTUAL_STEMS:
        # Sibley: the stem's lower/upper end next to the head is missed
        # (the net stops ~1.5 sp short, often no ink left there); accept a
        # stem that ends up to 2 sp from the head centre (stem_virtual)
        for sx, sy, sw, sh, _a2 in P["stem_st"]:
            scx = sx + sw / 2
            up = (x + w - 0.45 * sp <= scx <= x + w + 0.25 * sp
                  and cy - 2.0 * sp <= sy + sh < cy - 0.8 * sp)
            down = (x - 0.25 * sp <= scx <= x + 0.45 * sp
                    and cy + 0.8 * sp < sy <= cy + 2.0 * sp)
            if not (up or down):
                continue
            a, b = (int(sy + sh), int(y + 0.3 * h)) if up else \
                (int(y + 0.7 * h), int(sy))
            if b > a and (best is None or sh > best[3]):
                best = (sx, sy, sw, sh, up)
        if best is not None:
            P.setdefault("bridged", set()).add(int(i))
    if best is None and VIRTUAL_STEMS:
        best = virtual_stem(P, i, sp)
    return best


VIRTUAL_STEMS = True
FLAG2_AREA = 0.95       # sp^2 of flag ink from which a flag counts double
BEAM_CUTS = (0.2, 1.2, 2.0, 2.6)   # beam extent (sp): 1 / 2 / 3 / 4 levels
DOT_MIN_AREA = 0.09                # augmentation dot: min area (sp²)
DOT_DX = 1.75                      # ... and max gap right of the head (sp)
BEYOND = 1.5            # sp the beam window reaches past the stem end


def virtual_stem(P, i, sp):
    """A stem the net missed (Sibley: hair-thin, broken into dashes) under
    a beam: beam ink 1.5-5 sp above (up) / below (down) the head in the
    stem column, joined to the head by a mostly continuous ink column."""
    x, y, w, h, _a = P["head_st"][i]
    cy = P["head_c"][i][1]
    beam, ink = P["beam_only"], P["ink"]
    H, W = beam.shape
    for up in (True, False):
        c0, c1 = (x + w - 0.45 * sp, x + w + 0.25 * sp) if up else \
            (x - 0.25 * sp, x + 0.45 * sp)
        r0, r1 = (cy - 5.0 * sp, cy - 1.5 * sp) if up else \
            (cy + 1.5 * sp, cy + 5.0 * sp)
        c0, c1 = int(max(0, c0)), int(min(W, c1 + 1))
        r0, r1 = int(max(0, r0)), int(min(H, r1))
        if c1 <= c0 or r1 <= r0:
            continue
        rows = np.flatnonzero(beam[r0:r1, c0:c1].any(axis=1))
        if not len(rows):
            continue
        near = r0 + (rows[-1] if up else rows[0])       # beam edge at head
        a, b = (near, int(y + 0.2 * h)) if up else (int(y + 0.8 * h), near)
        if b - a < sp:
            continue
        # no ink requirement: on the binarized Sibley the stem's end at the
        # head is often wiped out entirely; the inference is marked
        # stem_virtual (review) instead
        col = ink[a:b, c0:c1].mean(axis=0)
        sx = c0 + int(np.argmax(col))
        far = r0 + (rows[0] if up else rows[-1])
        return (sx, far, 1, int(cy - far), True) if up else \
            (sx, int(cy), 1, int(far - cy), False)
    return None


def _near(v, cuts, tol):
    return any(abs(v - c) < tol for c in cuts)


def head_duration(P, i, sp, why=None):
    """Detector duration (quarters) of head component i, or None:
    hollow without stem = 4, hollow with stem = 2, filled = 1 / 2^levels;
    beam levels from the extent of beam ink in a band around the stem near
    its far end (beams always reach the stem), a flag = one level (a curled 8th flag
    crosses a measuring column twice, so hooks are not counted); x1.5 with
    an augmentation dot right of the head.

    why: a list that receives the reasons the reading is UNCERTAIN (review
    flags): dur_unread, stem_virtual, hollow_amb, beam_amb, flag_amb,
    dot_amb, head_lowconf."""
    why = [] if why is None else why
    x, y, w, h, _a = P["head_st"][i]
    cx, cy = P["head_c"][i]
    if P["head_conf"][i] < HEAD_CONF_MIN:
        why.append("head_lowconf")
    hf = P["hollow_frac"][i]
    if 0.25 <= hf <= 0.75 or (P["hollow_net"][i] and HOLE_MIN > 0
                              and HOLE_MIN - 0.02 <= P["hole"][i] < 0.12):
        why.append("hollow_amb")
    stem = find_stem(P, i, sp)
    if stem is not None and VIRTUAL_STEMS and (
            int(i) in P.get("bridged", ()) or (stem[2] == 1 and not any(
                tuple(s_[:4]) == tuple(stem[:4]) for s_ in P["stem_st"]))):
        why.append("stem_virtual")
    if P["hollow"][i]:
        dur = 2.0 if stem is not None else 4.0
    elif stem is None:
        why.append("dur_unread")
        return None
    else:
        sx, sy, sw, sh, up = stem
        far = sy if up else sy + sh
        # the window reaches BEYOND the detected stem end too: on Sibley the
        # net's stem often stops at the first beam or short of the beams;
        # only the beam cluster nearest the stem end is measured (below)
        r0, r1 = (far - BEYOND * sp, far + 2.6 * sp) if up else \
            (far - 2.6 * sp, far + BEYOND * sp)
        H, W = P["beam_only"].shape
        r0, r1 = int(max(0, r0)), int(min(H, r1))
        c0, c1 = int(max(0, sx - 0.5 * sp)), int(min(W, sx + sw + 0.5 * sp))
        levels = 0
        if r1 > r0 and c1 > c0:
            # beam levels from the EXTENT of beam ink along the stem (2 beams
            # < 2.0 sp: BGA's thick pairs reach ~1.9 sp once stems are whole); on the
            # heavy prints two beams merge into one run, so runs undercount
            # 16ths; measured on homr-correct notes (NBA/Rösler/BGA): one
            # beam <= ~0.75 sp, two 1.25-1.55 sp, three ~2.0-2.4 sp
            # measured in a narrow column at the stem (a steep beam across
            # the +-0.5 sp band adds its slope to the extent: BGA2 16ths
            # read as 32nds); the wide band only when the narrow one is empty
            n0 = int(max(0, sx + sw / 2 - 0.2 * sp))
            n1 = int(min(W, sx + sw / 2 + 0.2 * sp)) + 1
            prof = np.flatnonzero(P["beam_only"][r0:r1, n0:n1].any(axis=1))
            if not len(prof):
                prof = np.flatnonzero(
                    P["beam_only"][r0:r1, c0:c1].any(axis=1))
            if len(prof):
                # clusters of beam rows (gaps <= 0.7 sp: the white streak
                # between two beams); keep the one nearest the stem end
                cuts = np.flatnonzero(np.diff(prof) > 0.7 * sp)
                parts = np.split(prof, cuts + 1)
                f_ = far - r0
                prof = min(parts, key=lambda q: 0 if q[0] <= f_ <= q[-1]
                           else min(abs(q[0] - f_), abs(q[-1] - f_)))
            ext = (prof[-1] - prof[0] + 1) / sp if len(prof) else 0.0
            if len(prof):
                # strokes inside the cluster (rows without beam ink split
                # it): two beams usually show the white streak between
                strokes = 1 + int((np.diff(prof) > 1).sum())
                P.setdefault("bx", {})[int(i)] = [round(float(ext), 3),
                                                   strokes]
            # thresholds from beam extents of homr-correct notes (26 Nov,
            # Nr. 5/12/15/19/23): 8ths BGA <= ~1.05 (p95), NBA <= 0.69;
            # 16ths BGA >= 1.46, NBA >= 1.31 (p5).  1.0 read BGA's thick
            # 8th beams as 16ths; heldout beamed notes wrong 200 -> 167.
            # 2.6 stays: 2.9 helped BGA's 32nds but NBA/Rösler/Sibley 64ths
            # start at ~2.7 (tried: 208 wrong)
            if ext >= 0.2:
                levels = 1 if ext < BEAM_CUTS[1] else \
                    2 if ext < BEAM_CUTS[2] else \
                    3 if ext < BEAM_CUTS[3] else 4
                # two separate strokes below the 16th cut: Sibley's thin
                # double beams (ext 1.0-1.16) -- held-out 7 kept, 2 BGA lost
                if levels == 1 and strokes >= 2 and ext >= 0.9:
                    levels = 2
            if len(prof) and _near(ext, BEAM_CUTS, 0.15):
                why.append("beam_amb")
            if levels == 0:
                f0, f1 = int(max(0, sx)), int(min(W, sx + sw + 1.2 * sp))
                fa = P["flag"][r0:r1, f0:f1].sum() / (sp * sp)
                # flag strokes right next to the stem: separate runs of
                # flag ink in a column 0.1-0.4 sp right of the stem
                g0 = int(min(W - 1, sx + sw + 0.1 * sp))
                g1 = int(min(W, sx + sw + 0.4 * sp)) + 1
                col = P["flag"][r0:r1, g0:g1].any(axis=1)
                runs = _runs(col, sp) if col.any() else 0
                P.setdefault("fa", {})[int(i)] = [round(float(fa), 3),
                                                   int(runs)]
                if fa >= 0.15:
                    levels = 1
                    # a double flag (16th): two strokes at the stem (BGA:
                    # 68/99 16ths, never an 8th) or a flag area no 8th
                    # reaches (NBA 8ths <= 0.94 but 2/543, 16ths >= 0.96 in
                    # ~90 %; BGA 8ths <= 0.71); before, every flag counted
                    # one level and flagged 16ths read as 8ths
                    # (a flag_amb band 0.85-0.95 was tried: 1.7 % wrong,
                    # no better than unmarked bars -> not used)
                    if runs >= 2 or fa >= FLAG2_AREA:
                        levels = 2
                if 0.07 <= fa < 0.3:
                    why.append("flag_amb")
        dur = 1.0 / 2 ** min(levels, 4)
    if len(P["dot_c"]):
        dx = P["dot_c"][:, 0] - (x + w)
        dy = np.abs(P["dot_c"][:, 1] - cy)
        j = int(np.argmin(np.hypot(dx, dy)))
        P.setdefault("dd", {})[int(i)] = [
            round(float(dx[j] / sp), 2), round(float(dy[j] / sp), 2),
            round(float(P["dot_st"][j, 4] / sp / sp), 3)]
        # held-out dot geometry (26 Nov): real dots >= 0.11 sp² (one Rösler
        # 0.02), false ones (BGA head tips / specks right of the head)
        # 0.025-0.085; BGA dots sit up to 1.7 sp right.  28 -> 8 wrong
        area = P["dot_st"][:, 4] / (sp * sp)
        win = (dx >= 0) & (dx <= DOT_DX * sp) & (dy <= 0.7 * sp)
        if (win & (area >= DOT_MIN_AREA)).any():
            dur *= 1.5
        big = area >= DOT_MIN_AREA
        inner = (dx >= 0.1 * sp) & (dx <= 1.2 * sp) & (dy <= 0.5 * sp) & big
        outer = (dx >= -0.2 * sp) & (dx <= 2.0 * sp) & (dy <= 1.0 * sp)
        if (outer & big).any() and not inner.any() or \
                (win & (area >= 0.6 * DOT_MIN_AREA) & ~big).any():
            why.append("dot_amb")
    return dur


def tie_after(P, i, nxt, sp, why=None):
    """Is head i tied to the following note?  On the real prints the
    detector cannot tell long tie arcs from slurs (they come out mostly as
    `slur`), so a tie is decided by geometry: an arc (tie or slur class)
    leaves the head (starts within 1.2 sp right of it, centred <= 2.5 sp
    above/below) and ends at a head of the SAME height (|dy| <= 0.4 sp; also
    beyond the barline, so the next bar's first note counts), or runs off
    the right edge of the page image (tie into the next system).  `nxt` is
    unused (kept for the call signature)."""
    why = [] if why is None else why
    arcs = P["arc_st"]
    if not len(arcs):
        return False
    x, y, w, h, _a = P["head_st"][i]
    cy = P["head_c"][i][1]
    W = P["beam"].shape[1]
    hc = P["head_c"]
    for tx, ty, tw, th, _a2 in arcs:
        if not (x - 0.3 * sp <= tx <= x + w + 1.2 * sp) or tw < 0.8 * sp:
            continue
        if abs((ty + th / 2) - cy) > 2.5 * sp or th > 2.0 * sp:
            continue
        end = tx + tw
        if end >= W - 3 * sp:
            why.append("tie_edge")
            return True
        # a barline crossing the arc can cut it: the target head may lie up
        # to 3 sp beyond the piece's end
        near = (hc[:, 0] > x + w) & (hc[:, 0] >= end - 1.5 * sp) & \
            (hc[:, 0] <= end + 3.0 * sp)
        ady = np.abs(hc[:, 1] - cy)
        if (near & (ady <= 0.4 * sp)).any():
            if not (near & (ady <= 0.25 * sp)).any():
                why.append("tie_amb")
            return True
    return False


def printed_dur(du):
    """The printed (notated) value of a sounding duration: triplet notes
    (denominator 3) are printed as the next binary value (1/3 -> 1/2)."""
    return du * Fraction(3, 2) if du.denominator % 3 == 0 else du


def rhythm_flags(heads, P, sp):
    """rhythm: detector duration != homr's (tuplets skipped); tie: detector
    tie arc != homr's tie flag (triplets compared at their printed
    value).  Needs d["dur"], d["tie"] (pipeline mode,
    from the normalized reading) and the matched head index d["hc"]."""
    flags = []
    seq = [d for d in heads if "hc" in d and "dur" in d and not d["chord"]]
    for k, d in enumerate(seq):
        why = d.setdefault("why", [])
        hd = head_duration(P, d["hc"], sp, why)
        d["det_dur"] = hd
        du = printed_dur(d["dur"])
        if hd is not None and abs(float(du) - hd) > 1e-6:
            flags.append(("rhythm", d["hx"], d["hy"]))
        nxt = seq[k + 1]["hc"] if k + 1 < len(seq) else None
        det_tie = tie_after(P, d["hc"], nxt, sp, why)
        d["det_tie"] = det_tie
        if det_tie != bool(d.get("tie")):
            flags.append(("tie", d["hx"], d["hy"]))
    return flags


def systems(bars, sp):
    """Bars of one page grouped into staff systems (per reading: bars whose
    median head y is within 4 sp of the previous one), each list in reading
    order (= left to right)."""
    by_rd = defaultdict(list)           # one reading per system
    for bar in bars:
        hs = [d for d in bar["notes"] if not d["rest"]]
        if hs:
            by_rd[(bar.get("reading"), bar.get("tag"))].append(
                (float(np.median([d["y"] for d in hs])), bar))
    groups = []
    for lst in by_rd.values():
        lst.sort(key=lambda t: t[0])
        for ym, bar in lst:
            if groups and groups[-1][0] is lst and \
                    ym - groups[-1][1] <= 4 * sp:
                groups[-1][2].append(bar)
                groups[-1][1] = ym
            else:
                groups.append([lst, ym, [bar]])
    return [sorted(g, key=lambda bb: bb.get("idx", 0)) for _l, _y, g in groups]


def assign_bounds(bars, nh_c, bls, sp):
    """Barline bounds per bar, in place (bar["bounds"]).

    homr's x for a whole bar can lie over the previous bar (BGA Nr. 1 T
    b. 45: its three 8ths took b. 44's 16th heads, and every check fired
    on a correct reading); the bar extent from homr's own x then follows
    it.  The barlines of a system are in bar order: with as many barlines
    as bars (no line at the system start) or one more, bar k gets the k-th
    segment -- used when the detected heads per segment match homr's note
    groups in at least 3/4 of the bars (independent of homr's x), and then
    only for the bars that match."""
    for gbars in systems(bars, sp):
        n = len(gbars)
        ys = [d["y"] for bb in gbars for d in bb["notes"] if not d["rest"]]
        ymed = float(np.median(ys))
        xs = [d["x"] for bb in gbars for d in bb["notes"]]
        row = sorted(b[0] for b in bls
                     if b[1] - 1.5 * sp <= ymed <= b[2] + 1.5 * sp
                     and min(xs) - 8 * sp < b[0] < max(xs) + 8 * sp)
        bl = []
        for x in row:                    # double barlines count once
            if bl and x - bl[-1] < 1.2 * sp:
                bl[-1] = x
            else:
                bl.append(x)
        if len(bl) == n + 1:
            segs = list(zip(bl[:-1], bl[1:]))
        elif len(bl) == n:
            segs = [(None, bl[0])] + list(zip(bl[:-1], bl[1:]))
        else:
            continue
        band = (nh_c[:, 1] > min(ys) - 3 * sp) & \
            (nh_c[:, 1] < max(ys) + 3 * sp) if len(nh_c) else None
        match = []
        for bb, (l_, r_) in zip(gbars, segs):
            ng = sum(1 for d in bb["notes"]
                     if not d["rest"] and not d["chord"])
            lo = l_ if l_ is not None else min(d["x"] for d in bb["notes"]) \
                - 3 * sp
            nh = int((band & (nh_c[:, 0] > lo + 0.3 * sp)
                      & (nh_c[:, 0] < r_ - 0.3 * sp)).sum()) \
                if band is not None else -1
            match.append(nh == ng)
        if sum(match) >= 0.75 * n:
            # only bars whose own segment holds their heads (Nr. 1 T 147,
            # Nr. 5 S 1: a wrong segment turned every note into a phantom)
            for bb, sg, ok in zip(gbars, segs, match):
                if ok:
                    bb["bounds"] = sg


def calibrate_x(bars, nh_c, sp):
    """Per-system linear correction of homr's anchor x (imgpos) in place.

    homr's positions can be compressed and shifted for a whole system (BGA
    Nr. 30 T, first system, indented for "Evangelist." and the title:
    anchors up to 25 sp left of their heads), beyond what the per-bar shift
    of align_shift absorbs; every check then fires on a correct reading.
    homr's note ORDER is reliable: when the staff band of one system holds
    as many detected heads as homr has notes there, they are paired in
    order; otherwise all anchors of the system (reading order) are aligned
    to the heads, x' = a x + b is refitted on the pairs (start: anchor span
    onto head span), and the map is kept when it fits clearly better.
    Each note keeps its raw x in "x0"."""
    if len(nh_c) < 4:
        return
    for gbars in systems(bars, sp):
        anc = []
        for bar in gbars:
            for d in bar["notes"]:
                if not d["rest"] and not d["chord"]:
                    anc.append(d)
        if len(anc) < 4:
            continue
        ys = [d["y"] for d in anc]
        band = (nh_c[:, 1] > min(ys) - 3 * sp) & (nh_c[:, 1] < max(ys) + 3 * sp)
        hx = np.sort(nh_c[band, 0])
        if len(hx) < 4:
            continue
        ax = np.array([d["x"] for d in anc], float)
        if len(hx) == len(anc):
            # as many heads on the staff as homr has notes: pair in order
            # (Nr. 30 T system 1: 17 = 17, homr's x out of order by up to
            # 17 sp); chord notes take their group's x
            for d, x in zip(anc, hx):
                d.setdefault("x0", d["x"])
                d["x"] = float(x)
            for bar in gbars:
                last = None
                for d in bar["notes"]:
                    if d["rest"]:
                        continue
                    if d["chord"] and last is not None:
                        d.setdefault("x0", d["x"])
                        d["x"] = last["x"]
                    else:
                        last = d
            continue

        def fit_cost(a, b):
            m, cost = align(list(a * ax + b), list(hx), sp, cost=True)
            return m, cost
        _m0, c0 = fit_cost(1.0, 0.0)
        span = ax.max() - ax.min()
        if span < sp:
            continue
        a = (hx.max() - hx.min()) / span
        b = hx.min() - a * ax.min()
        best = (c0, 1.0, 0.0)
        for _it in range(4):
            m, c = fit_cost(a, b)
            if c < best[0]:
                best = (c, a, b)
            if len(m) < 4:
                break
            pa = np.array([ax[i] for i in m])
            ph = np.array([hx[j] for j in m.values()])
            res = np.abs(a * pa + b - ph)
            keep = res <= max(2 * sp, np.percentile(res, 75))
            if keep.sum() < 4:
                break
            a, b = np.polyfit(pa[keep], ph[keep], 1)
            if not 0.6 <= a <= 1.6:
                break
        c, a, b = best
        if (a, b) == (1.0, 0.0) or c > c0 - 2.0:   # clearly better only
            continue
        for bar in gbars:
            for d in bar["notes"]:
                d.setdefault("x0", d["x"])
                d["x"] = a * d["x0"] + b


CLEF_BOTTOM = {"G2": 30, "F4": 18, "F3": 20}   # diatonic no. of the bottom line


def clef_offset(clef):
    """homr's diatonic pitch minus steps above the bottom line for a clef
    like 'G2', 'F4', 'C3' (C clef on line L: C4 = 28 sits on line L)."""
    if clef in CLEF_BOTTOM:
        return CLEF_BOTTOM[clef]
    if clef and clef[0] == "C":
        return 28 - 2 * (int(clef[1]) - 1)
    return None


def run_checks(jobs, model, key_ref=None, clef_ref=None, log=print):
    """Detector pass + all checks over {page png: [bar reading dicts]}.
    key_ref: {mvt: fifths} (known keys; default the majority of the run).
    clef_ref: f(src, voice) -> expected offset (default: the mode of the
    run, which needs several movements to be robust)."""
    rows = []
    t0 = time.time()
    for k, (png, bars) in enumerate(sorted(jobs.items())):
        im = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        sp, _t = staffspace.estimate(im)
        sp = sp or 20.0
        pred, cm = predict(model, im, norm=True, conf=True)
        ink = im < 200
        P = page_masks(pred, ink, sp, cm)
        nh_c = P["head_c"]
        if model.out.out_channels <= 13:
            P = None              # a v3 model has no beam/flag/tie/hollow
        ac_c, _ = components((pred == 4) & ink, 0.05 * sp * sp)
        bls = barlines(pred, ink, sp)
        staff = ((pred == 1) & ink).astype(np.uint8)
        Pm = page_masks(pred, ink, sp, cm) if P is None else P
        calibrate_x(bars, nh_c, sp)
        assign_bounds(bars, nh_c, bls, sp)
        for bar in bars:
            flags, offs = check_bar(bar["notes"], sp, nh_c, ac_c, bls, staff,
                                    P, bar.get("bounds"))
            for d in bar["notes"]:
                if "hc" in d and Pm["head_conf"][d["hc"]] < HEAD_CONF_MIN \
                        and "head_lowconf" not in d.get("why", []):
                    d.setdefault("why", []).append("head_lowconf")
            rows.append({k_: bar.get(k_) for k_ in
                         ("mvt", "voice", "bar", "idx", "reading", "src",
                          "homr", "checked", "wrong", "aligned", "ev_all",
                          "oct_shift")}
                        | {"png": png, "flags": [
                            [f, round(float(x)), round(float(y))]
                            for f, x, y in flags],
                           # review: detector decisions that are UNCERTAIN
                           # ([reason, x, y]); the bar needs a second look
                           # even when no check fired
                           "review": [
                               [w_, round(float(d["hx"])),
                                round(float(d["hy"]))]
                               for d in bar["notes"] if "hx" in d
                               for w_ in dict.fromkeys(d.get("why", []))],
                           "notes_dbg": [
                               [str(d.get("dur")), d.get("det_dur"),
                                d.get("tie"), d.get("det_tie"),
                                round(float(d["hx"])), round(float(d["hy"])),
                                int(d["hc"]),
                                round(float(P["hole"][d["hc"]]), 3)
                                if P is not None else None,
                                bool(P["hollow_net"][d["hc"]])
                                if P is not None else None,
                                sorted(set(d.get("why", []))),
                                P.get("fa", {}).get(int(d["hc"]))
                                if P is not None else None,
                                P.get("bx", {}).get(int(d["hc"]))
                                if P is not None else None,
                                P.get("dd", {}).get(int(d["hc"]))
                                if P is not None else None]
                               for d in bar["notes"] if "hc" in d],
                           "ledger": [[diatonic(d), bool(d["ledger"][0]),
                                       bool(d["ledger"][1]),
                                       round(float(d["hx"])),
                                       round(float(d["hy"]))]
                                      for d in bar["notes"]
                                      if "ledger" in d],
                           "fifths": bar["notes"][0]["fifths"],
                           "steps": sorted({d["step"] for d in bar["notes"]
                                            if not d["rest"]}),
                           "per_note": per_note_reading(bar["notes"],
                                                        bar["homr"])
                           if bar.get("homr") else None,
                           "offsets": [[dia, round(float(pf), 3),
                                        round(float(x)), round(float(y))]
                                       for dia, pf, x, y in offs],
                           "_notes": bar["notes"]})
        if (k + 1) % 20 == 0:
            log(f"  {k + 1}/{len(jobs)} pages ({time.time() - t0:.0f}s)",
                  flush=True)

    # key check: homr's running key signature vs the movement's majority
    # over every bar reading of every edition and voice (all voices of a
    # BWV 248 movement share the key); a misread key re-spells every note
    # of the affected steps without any printed accidental involved
    keys = defaultdict(list)
    for r in rows:
        keys[r["mvt"]].append(r["fifths"])
    key_mode = {m: max(set(v), key=v.count) for m, v in keys.items()}
    key_mode.update({m: f for m, f in (key_ref or {}).items()
                     if m in key_mode and f is not None})
    for r in rows:
        km = key_mode[r["mvt"]]
        if r["fifths"] != km and any(
                key_alter(r["fifths"], st) != key_alter(km, st)
                for st in r["steps"]):        # only if a note is affected
            r["flags"].append(["key", 0, 0])
    log("movement keys (fifths):", key_mode)

    # clef calibration: the usual offset per edition+voice (mode over all
    # bars of the run); a note off by 1 is a step error, by more a clef /
    # octave error.  Needs several movements per run to be robust against a
    # whole movement read in the wrong clef.
    # Then a per-edition sub-step bias of the measured position (heavy
    # 19th-c. heads sit lower against thick lines: BGA/Rösler read 12-21 %
    # of correct notes one step high when rounded raw) is removed: median of
    # the fractional residual over all notes at the mode offset.
    mode, bias = {}, {}
    by = defaultdict(list)
    for r in rows:
        by[(r["src"], r["voice"])] += [dia - int(round(pf))
                                       for dia, pf, _x, _y in r["offsets"]]
    for k_, v in by.items():
        if v:
            vals, cnt = np.unique(v, return_counts=True)
            mode[k_] = int(vals[cnt.argmax()])
    if clef_ref:
        for k_ in list(mode):
            ref = clef_ref(*k_)
            if ref is not None:
                mode[k_] = ref
    res = defaultdict(list)
    for r in rows:
        m = mode.get((r["src"], r["voice"]))
        for dia, pf, _x, _y in r["offsets"]:
            if m is not None and abs(pf - (dia - m)) < 0.75:
                res[r["src"]].append(pf - (dia - m))
    bias = {k_: float(np.median(v)) for k_, v in res.items() if v}
    # ledger_missing: homr's pitch (at the clef offset) needs a ledger line
    # that is not printed -> the note is a step off, or no note at all
    for r in rows:
        m = mode.get((r["src"], r["voice"]))
        if m is None:
            continue
        for dia, thr, near, x, y in r.get("ledger", []):
            if ledger_missing(dia - m, thr, near):
                r["review"].append(["ledger_missing", x, y])
    # A clef/octave misread shifts every note of the bar alike, a mismeasured
    # staff moves single notes: pitch_clef needs >= 2 notes sharing the same
    # shift of >= 2 steps (validated: P 0.31 -> 0.67, false alarms 3.6 % ->
    # 0.5 %); single deviations stay as pitch_step / pitch_odd (info only).
    for r in rows:
        m = mode.get((r["src"], r["voice"]))
        if m is None:
            continue
        devs = [(dia - int(round(pf - bias.get(r["src"], 0.0))) - m, x, y)
                for dia, pf, x, y in r["offsets"]]
        # a head measured near half-way between two staff positions:
        # its pitch check could go either way
        for dia, pf, x, y in r["offsets"]:
            fr = pf - bias.get(r["src"], 0.0)
            if abs(fr - round(fr)) > POS_AMB:
                r["review"].append(["pos_amb", x, y])
        # the detector's own diatonic pitch per head (for the proposal):
        # none where the position is ambiguous or a needed ledger line is
        # missing (a blob or a misplaced head)
        lm = {(x, y) for w_, x, y in r["review"] if w_ == "ledger_missing"}
        for d in r.get("_notes") or []:
            if "posf" not in d or d["rest"]:
                continue
            fr = d["posf"] - bias.get(r["src"], 0.0)
            ok = abs(fr - round(fr)) <= POS_AMB and \
                (round(float(d["hx"])), round(float(d["hy"]))) not in lm
            d["det_dia"] = int(round(fr)) + m if ok else None
        cnt = defaultdict(int)
        for dv, _x, _y in devs:
            cnt[dv] += 1
        for dv, x, y in devs:
            if dv == 0:
                continue
            kind = "pitch_step" if abs(dv) == 1 else \
                ("pitch_clef" if cnt[dv] >= 2 else "pitch_odd")
            r["flags"].append([kind, x, y])
    log("position bias (steps):",
          {k_: round(v, 2) for k_, v in sorted(bias.items())})
    log("clef offsets (edition, voice): ", dict(sorted(mode.items())))

    return rows


# reasons a detector decision is uncertain (row["review"], flags.json
# "review"): head_lowconf (mean softmax < HEAD_CONF_MIN), hollow_amb,
# stem_virtual, dur_unread, beam_amb / flag_amb / dot_amb (measurement near
# a rule threshold), tie_edge / tie_amb, acc_amb (accidental at the edge of
# its search window), pos_amb (head half-way between staff positions),
# ledger_missing (head outside the staff without its ledger line: a blob
# or a misplaced head)
REVIEW_KINDS = ("head_lowconf", "hollow_amb", "stem_virtual", "dur_unread",
                "beam_amb", "flag_amb", "dot_amb", "tie_edge", "tie_amb",
                "acc_amb", "pos_amb", "ledger_missing")

# calibrated P(bar reading wrong): flagged by RECOMMENDED_PROD -> P_FLAGGED;
# else the highest rate among its diagnostic flags (P_DIAG: checks too noisy
# to drop a reading, but they mark risk) and review reasons; else P_CLEAN
# (verified: no check fired, the detector was sure everywhere).
# Measured on the heldout movements 1/5/12/23 against what each edition
# prints (per-edition truth; review_calib, 26 Nov, L+M ensemble);
# recalibrate when model or rules change.
P_FLAGGED = 0.95     # 26 Nov, with calibrate_x: 144/149 flagged bars wrong
P_CLEAN = 0.001
P_DIAG = {"rhythm": 0.237, "unread_acc": 0.183, "pitch_odd": 0.140,
          "tie": 0.134, "carried_acc": 0.070, "missed_note": 0.060,
          "phantom_note": 0.053, "pitch_step": 0.027}
P_REASON = {"acc_amb": 0.179, "beam_amb": 0.14, "stem_virtual": 0.10,
            "dot_amb": 0.092, "flag_amb": 0.083, "head_lowconf": 0.07,
            "pos_amb": 0.032, "dur_unread": 0.044,
            # n < 30 on the heldout set: rates shrunk towards ~0.05
            "hollow_amb": 0.03, "tie_amb": 0.05, "tie_edge": 0.05,
            # 26 Nov: 7/8 unflagged bars wrong (Sibley step errors, the
            # 1 S 149 blob); 0.875 shrunk for n = 8
            "ledger_missing": 0.80}


# per-edition rates where an edition differs clearly from the pooled one
# (heldout, bars without a production flag, n >= 15; shrunk towards the
# pooled rate with weight 10): NBA misses a note homr has 4/16 (BGA 1/23);
# BGA's unread accidentals 13/33 and rhythm 18/40, bga2 rhythm 13/25
P_DIAG_ED = {("nba", "missed_note"): 0.18, ("bga", "missed_note"): 0.05,
             ("bga", "unread_acc"): 0.35, ("bga", "rhythm"): 0.40,
             ("bga2", "rhythm"): 0.40}


def bar_risk(flag_kinds, reasons, src=None):
    """Calibrated probability that a bar reading is wrong (src: edition of
    the reading, for P_DIAG_ED)."""
    if any(k in RECOMMENDED_PROD for k in flag_kinds):
        return P_FLAGGED
    return max([P_CLEAN] + [P_REASON.get(r, 0.05) for r in reasons]
               + [P_DIAG_ED.get((src, k), P_DIAG[k])
                  for k in flag_kinds if k in P_DIAG])


# production flag set: the pitch checks run on the NORMALIZED reading (what
# merge votes on), so a misread key that norm did not fix shows up as
# missing_acc against the true key; "key" (homr's raw key) is not needed
RECOMMENDED_PROD = ("pitch_clef", "missing_acc")


def parse_spelled(name):
    """music21 nameWithOctave ('C#5', 'B-4', 'F##3') -> (step, alter, octave)."""
    m = re.fullmatch(r"([A-G])([#-]*)(-?\d+)", name or "")
    if not m:
        return None
    return m[1], m[2].count("#") - m[2].count("-"), int(m[3])


def build_proposal(ev_all, heads, fifths, oct_shift, use_dur=True):
    """The detector's version of one normalized bar reading: homr's events
    with each head's MEASURED staff position as pitch (det_dia), spelled
    by what is printed -- a head the detector sees NO accidental before
    takes the key signature's alteration or the one carried in the bar
    (held-out: fixes 109 of 110 bars flagged missing_acc whose only error
    is an accidental; homr ignoring the key's C sharp in the C clefs is
    one such case), a head with a printed accidental keeps homr's -- and,
    with use_dur, the detector's duration where it read one without any
    uncertainty reason (onsets re-summed).
    [[onset, midi, dur, tie]] or None when nothing changes."""
    if any(d.get("chord") for d in heads):
        return None
    out, changed, it, state = [], False, iter(heads), {}
    for e in ev_all:
        on, p, du, tie = Fraction(e[0]), e[1], Fraction(e[2]), \
            bool(e[3]) if len(e) > 3 else False
        if p is not None:
            d = next(it, None)
            if d is None:
                return None
            n = diatonic(d) + 7 * oct_shift          # normalized frame
            dd = d.get("det_dia")
            if dd is not None:
                n = dd + 7 * oct_shift
            st, oc = STEPS[n % 7], n // 7
            if d.get("printed") is False:
                al = state.get((st, oc), key_alter(fifths, st))
            else:
                al = d["alter"]
            state[(st, oc)] = al
            q = 12 * (oc + 1) + SEMI[st] + al
            if q != p:
                p, changed = q, True
            dt = d.get("det_dur")
            if use_dur and dt is not None and not d.get("why") and \
                    du.denominator % 3 and abs(float(du) - dt) > 1e-6:
                du = Fraction(dt).limit_denominator(64)
                changed = True
        out.append([on, p, du, tie])
    if not changed:
        return None
    t = out[0][0] if out else Fraction(0)
    for x in out:                       # onsets follow the durations
        x[0] = t
        t += x[2]
    return [[str(a_), p_, str(c_), tie_] for a_, p_, c_, tie_ in out]


def layer_notes(notes, layer, mode):
    """The XML notes of one layer of a measure (norm.layer_source): mode
    "voices" -> the notes of the layer-th <voice>, "chords" -> the top
    (layer 1) or bottom (layer 2) note of every chord, "empty" -> none,
    else all notes."""
    if mode == "empty":
        return []
    if mode == "voices":
        vs = sorted({n.get("voice", 1) for n in notes})
        want = vs[min(layer, len(vs)) - 1]
        return [n for n in notes if n.get("voice", 1) == want]
    if mode == "chords":
        groups = []
        for n in notes:
            if n["chord"] and groups and not n["rest"]:
                groups[-1].append(n)
            else:
                groups.append([n])
        pick = min if layer == 1 else max          # image y: top note = min
        return [g[0] if g[0]["rest"] else pick(g, key=lambda n: n["y"]) for g in groups]
    return notes


def pipeline(mdir, nr, model, out_dir, log=print, srcs=None):
    """Production mode (mvt_pipeline.sh / pipeline.sh step `check`): flag
    every measure of every normalized homr reading of one movement; writes
    <out_dir>/<reading>.flags.json = {"recommended": [...], "bars":
    {measure index: [flag kinds]}} for merge.py --checker=<out_dir>.

    Note positions come from homr's MusicXML (`imgpos`), pitches from the
    normalized reading norm/<reading>.json (1:1 measures; a measure whose
    pitched events do not pair 1:1 with the XML notes gets no pitch flags).
    Expected clefs from voices.py (NBA_CLEF for NBA/Rösler/Sibley, BGA_CLEF
    for BGA); the true key from movements.json when fixed, else the
    majority of homr's key signatures."""
    paths.project_modules()
    import voices
    cfg = json.load(open(paths.project_file("movements.json"))).get(
        str(nr), {})
    key = cfg.get("key") if isinstance(cfg.get("key"), int) else None

    # instruments of the full score (orch_pipeline.sh: one stack per
    # instrument, e.g. Vl1-01.png): clef from orchestra.json; staves the
    # source writes transposed ("<src>_orch_transpose" in movements.json,
    # BGA trumpets/timpani in C) are checked in their written key C
    orch = json.load(open(paths.project_file("orchestra.json")))
    OCLEF = {"treble": "G2", "bass": "F4", "alto": "C3", "tenor": "C4"}

    def transposed(src, voice):
        lk = "bga" if src == "bga2" else src
        return voice in cfg.get(f"{lk}_orch_transpose", {})

    def clef_ref(src, voice):
        if voice in voices.ALL:
            table = voices.BGA_CLEF if src.startswith("bga") else voices.NBA_CLEF
            return clef_offset(table.get(voice))
        # the staff's clef (orch_stack.staff_clef: Nr. 19 Obc1 on the treble staff "Obc1/Vl2")
        from orch_stack import layout, staff_clef
        try:
            st = next(s for s in layout(cfg, src) if voice.split(".")[0] in s.split("_"))
            return clef_offset(OCLEF.get(staff_clef(st, orch)))
        except (KeyError, StopIteration):
            return clef_offset(OCLEF.get(orch.get(voice, {}).get("clef")))
    xml = {}                                  # (src, voice) -> [(png, notes)]
    fifths_seen = []
    for d in sorted(glob.glob(os.path.join(mdir, "omr", "homr", "*"))):
        src = os.path.basename(d)
        if srcs and src not in srcs:
            continue
        for f in sorted(glob.glob(os.path.join(d, "[A-Z]*-[0-9][0-9].musicxml"))):
            ms = parse_measures(f)
            xml.setdefault((src, os.path.basename(f)[:-len("-01.musicxml")]), []).extend(
                (f[:-9] + ".png", mm) for mm in ms)
            fifths_seen += [mm[0]["fifths"] for mm in ms if mm]
    if key is None and fifths_seen:
        key = max(set(fifths_seen), key=fifths_seen.count)
    jobs = defaultdict(list)
    readings = []
    for (src, staff), meas in sorted(xml.items()):
        # readings of this staff: a voice / instrument (layer 1) and its
        # second layer "<ID>.2"; a staff of two instruments "Ob1_Ob2" ->
        # Ob1 (layer 1), Ob2 (layer 2) (norm.py --layer, orch_pipeline.sh)
        parts = staff.split("_")
        layers = list(zip(parts, (1, 2))) if len(parts) == 2 else \
            [(staff, 1), (staff + ".2", 2)]
        for part, layer in layers:
            voice = part.split(".")[0]
            for nf in sorted(glob.glob(os.path.join(
                    mdir, "norm", f"{src}-homr*-{part}.json"))):
                name = os.path.basename(nf)[:-5]
                nj = json.load(open(nf))
                nmeas, oct_shift = nj["measures"], nj.get("shift", 0) // 12
                modes = nj.get("layer_modes")
                readings.append(name)
                for idx, (png, notes) in enumerate(meas):
                    if modes and idx < len(modes):
                        notes = layer_notes(notes, layer, modes[idx])
                    if not notes:
                        continue
                    notes = [dict(x) for x in notes]
                    heads = [x for x in notes if not x["rest"]]
                    ev = [e for e in nmeas[idx] if e[1] is not None] \
                        if idx < len(nmeas) else []
                    sp_ = [parse_spelled(e[4]) for e in ev]
                    aligned = len(ev) == len(heads) and all(sp_)
                    if aligned:
                        for x, (st, al, oc), e in zip(heads, sp_, ev):
                            x.update(step=st, alter=al, octave=oc - oct_shift,
                                     dur=Fraction(e[2]), tie=bool(e[3]))
                    tr = transposed(src, voice)
                    for x in notes:
                        x["fifths"] = 0 if tr else key if key is not None else x["fifths"]
                    # a note tied over the barline keeps its accidental
                    prev = [e for e in nmeas[idx - 1] if e[1] is not None] \
                        if 0 < idx <= len(nmeas) else []
                    tied_in = None
                    if prev and prev[-1][3] and parse_spelled(prev[-1][4]):
                        st, al, oc = parse_spelled(prev[-1][4])
                        tied_in = (st, oc - oct_shift, al)
                    required_accidentals(notes, tied_in if aligned else None)
                    jobs[png].append({"mvt": f"{nr}/C" if tr else nr, "voice": voice, "idx": idx,
                                      "reading": name, "src": src,
                                      "notes": notes, "aligned": aligned,
                                      "ev_all": nmeas[idx] if idx < len(nmeas)
                                      else [], "oct_shift": oct_shift})
    log(f"check {mdir}: {sum(map(len, jobs.values()))} measures of "
        f"{len(readings)} readings on {len(jobs)} pages, key {key}")
    rows = run_checks(jobs, model, key_ref={nr: key, f"{nr}/C": 0}, clef_ref=clef_ref,
                      log=log)
    os.makedirs(out_dir, exist_ok=True)
    per = defaultdict(dict)
    rev = defaultdict(dict)
    risk = defaultdict(dict)
    # held-out (Nr. 1/5/12/23): on flagged bars the proposal equals the
    # edition's text in 128 of 143 wrong readings and breaks 3 of 5 right
    # ones (pitch only: 123); on unflagged bars it breaks 235 right
    # readings, so merge.py votes for it only in place of a dropped reading
    prop = defaultdict(dict)
    for r in rows:
        if r.get("aligned") and r.get("ev_all"):
            heads = [d for d in r["_notes"] if not d["rest"]]
            pr = build_proposal(r["ev_all"], heads, r["fifths"],
                                r.get("oct_shift", 0))
            if pr:
                prop[r["reading"]][str(r["idx"])] = pr
        risk[r["reading"]][str(r["idx"])] = round(bar_risk(
            {f[0] for f in r["flags"]}
            if r.get("aligned", True) else
            {f[0] for f in r["flags"] if not f[0].startswith("pitch")
             and not f[0].endswith("_acc")},
            {w_[0] for w_ in r.get("review") or []},
            r["reading"].split("-")[0]), 3)
        if r.get("review"):
            rev[r["reading"]][str(r["idx"])] = sorted(
                {w_[0] for w_ in r["review"]})
        ks = {f[0] for f in r["flags"]} - {"key"}
        if not r.get("aligned", True):
            ks = {k for k in ks if not k.startswith("pitch")
                  and not k.endswith("_acc")}
        per[r["reading"]][str(r["idx"])] = sorted(ks)
    n_flag = 0
    for name in readings:
        b = per.get(name, {})
        with open(os.path.join(out_dir, f"{name}.flags.json"), "w") as f:
            # "review": per measure, the reasons the DETECTOR was unsure
            # (see REVIEW_KINDS) -- double-check these bars even unflagged
            # "risk": per measure, calibrated P(reading wrong) (bar_risk)
            # "proposal": per measure, the detector's version of the bar
            # (measured pitches, read durations), where it differs
            json.dump({"recommended": list(RECOMMENDED_PROD), "bars": b,
                       "review": rev.get(name, {}),
                       "risk": risk.get(name, {}),
                       "proposal": prop.get(name, {})}, f)
        n_flag += sum(1 for ks in b.values()
                      if any(k in RECOMMENDED_PROD for k in ks))
    log(f"check: {n_flag} flagged measures -> {out_dir}")
    if paths.env("CHECK_DEBUG"):
        with open(os.path.join(out_dir, "_debug.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k) for k in
                                    ("reading", "idx", "png", "notes_dbg",
                                     "flags", "review")}) + "\n")


# ---------------------------------------------------------------------------
# Generic mode (--manifest): any page image with bars and note positions.
# Nothing of the BWV layout (movements.json, orchestra.json, voices.py,
# stacks, norm JSON) is used; clef and key come with every bar.
# ---------------------------------------------------------------------------

MANIFEST_VERSION = 1
# risk floor of a bar with unchecked aspects (not_checked non-empty): NOT
# calibrated (the pooled default of an unknown review reason); such a bar
# must never get P_CLEAN
P_PARTIAL = 0.05
# notes / heads closer in x than COL_GAP[0] head widths (the page's median;
# the heads of a second touch) form one column; in sp at least [1], at most
# [2], and [3] when the page has no single head to measure
COL_GAP = (1.1, 1.3, 1.6, 1.45)
PAIR_STEPS = 1.6        # staff steps a head may lie from its note's expected
#                         place and still be that note's head (1: pitch_step)
SPLIT_H = 1.6           # sp: a head component this tall holds several heads
SPLIT_W = 2.1           # ... or this wide (unison or second, side by side)
# --photo (off by default; the defaults above give the shipped output):
TILT_TOL = 1.0          # sp a column's staff lines may lie from the bar's
PHOTO_TILT_TOL = 2.0    # photos: a tilted staff moves > 1 sp over one bar
PHOTO_SPLIT = False     # photos: also split a second (two heads offset)
SECOND_W = 1.75         # sp: ... a component this wide and
SECOND_H = 1.3          # this tall (Taizé: 1.9-2.0 x 1.5-1.6 sp, one head
#                         about 1.25 x 1.0) is two heads side by side
BIAS_MIN_N = 10         # measured notes a page needs for its position bias
# what the generic mode never verifies, in any bar (written to the result)
MANIFEST_LIMITS = (
    "key: taken from the manifest, not verified",
    "clef: taken from the manifest, a wrong one shows only as pitch_clef",
    "rests: neither presence nor value verified",
    "rhythm and ties: only in bars of one voice without chords",
    "risk: constants calibrated on BWV 248, use for ordering")


def flatten(gray, sp):
    """Flat-field a page for the detector and the ink mask: the paper of a
    phone photo is grey and unevenly lit (Ännchen photo: paper median 166,
    `< 200` called the whole page ink).  Background = grey closing over
    2.5 sp (removes every stroke) + blur at reduced scale; the page is
    divided by it.  A clean white scan passes nearly unchanged."""
    f = min(1.0, 8.0 / sp)
    small = cv2.resize(gray, None, fx=f, fy=f,
                       interpolation=cv2.INTER_AREA) if f < 1 else gray
    k = 2 * int(round(1.25 * sp * f)) + 1
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), 2.0 * sp * f)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]),
                    interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # dark surroundings (table, book edge) are not paper: do not amplify
    bg = np.maximum(bg, max(1.0, 0.5 * float(np.percentile(bg, 90))))
    return np.clip(gray.astype(np.float32) * (255.0 / bg), 0,
                   255).round().astype(np.uint8)


def clef_offset_any(clef):
    """Diatonic number of the bottom staff line for a manifest clef: sign +
    line with an optional octave shift ('G2', 'F4', 'C3', 'G2-8', 'G2+15');
    None for anything else (percussion, TAB, missing)."""
    m = re.fullmatch(r"([GFC])([1-5])(?:([+-])(8|15))?", clef or "")
    if not m:
        return None
    off = {"G": 32, "F": 24, "C": 28}[m[1]] - 2 * (int(m[2]) - 1)
    if m[3]:
        off += (1 if m[3] == "+" else -1) * (7 if m[4] == "8" else 14)
    return off


def split_heads(P, sp):
    """The page's noteheads: (centres (n, 2), component index (n,), parts
    of that component (n,)).  Heads a third apart on one stem touch and come
    out as ONE component (Ännchen photo: 1.85-2.3 sp tall, single heads
    0.9-1.25 sp); such a component is cut along its long side into as many
    equal parts as heads fit in, the centroid of each part is a head."""
    cs, comp, parts = [], [], []
    lab, ids = P["head_lab"], P["head_ids"]
    for i, (x, y, w, h, _a) in enumerate(P["head_st"]):
        n, vert = 1, True
        if h >= SPLIT_H * sp:
            n = int(round(h / (1.1 * sp)))
        elif w >= SPLIT_W * sp:
            n, vert = int(round(w / (1.25 * sp))), False
        if PHOTO_SPLIT and n < 2 and w >= SPLIT_W * sp:
            n, vert = int(round(w / (1.25 * sp))), False
        if PHOTO_SPLIT and n < 2 and w >= SECOND_W * sp \
                and h >= SECOND_H * sp:
            n, vert = 2, False
        got = []
        if n >= 2:
            yy, xx = np.nonzero(lab[y:y + h, x:x + w] == ids[i])
            cut = np.minimum(((yy if vert else xx) * n) // (h if vert else w),
                             n - 1)
            got = [(x + float(xx[cut == k].mean()),
                    y + float(yy[cut == k].mean()))
                   for k in range(n) if (cut == k).any()]
        if len(got) < 2:
            got = [(float(P["head_c"][i][0]), float(P["head_c"][i][1]))]
        cs += got
        comp += [i] * len(got)
        parts += [len(got)] * len(got)
    return (np.array(cs, float).reshape(-1, 2), np.array(comp, int),
            np.array(parts, int))


def _columns(xs, gap):
    """Indices of xs grouped into columns (sorted by x; a new column where
    the step to the previous x exceeds gap)."""
    cols = []
    for i in sorted(range(len(xs)), key=lambda i_: (xs[i_], i_)):
        if cols and xs[i] - xs[cols[-1][-1]] <= gap:
            cols[-1].append(i)
        else:
            cols.append([i])
    return cols


def join_columns(ncols, nx, hcols, hxs, amap, reach):
    """Repair columns the two clusterings cut differently, in place (a
    second on the Ännchen photo: heads 1.19 sp apart = one head column,
    the notes' x 1.26 sp apart = two note columns, so one note had no head
    and one head no note): an unmatched note column next to a matched one
    whose head column has heads to spare joins it; an unmatched head
    column next to a matched one whose notes lack heads likewise."""
    nsl = lambda c: len({diatonic(d) for d in c})
    for ci in range(len(ncols)):
        for cj in (ci - 1, ci + 1):
            if ci not in amap and ncols[ci] and cj in amap and \
                    abs(nx[ci] - nx[cj]) <= reach and \
                    len(hcols[amap[cj]]) > nsl(ncols[cj]):
                ncols[cj] += ncols[ci]
                ncols[ci] = []
    back = {h: c for c, h in amap.items()}
    for hj in range(len(hcols)):
        for hk in (hj - 1, hj + 1):
            if hj not in back and hcols[hj] and hk in back and \
                    abs(hxs[hj] - hxs[hk]) <= reach and \
                    nsl(ncols[back[hk]]) > len(hcols[hk]):
                hcols[hk] += hcols[hj]
                hcols[hj] = []


def pair_column(ys, hys, unit, max_d, skip):
    """{index into ys: index into hys}: monotone pairing in y of a
    column's notes with its heads, no pair farther apart than max_d units."""
    so = sorted(range(len(ys)), key=lambda i: (ys[i], i))
    ho = sorted(range(len(hys)), key=lambda j: (hys[j], j))
    m = align([ys[i] for i in so], [hys[j] for j in ho], unit,
              max_dx=max_d, skip=skip)
    return {so[i]: ho[j] for i, j in m.items()}


def manifest_need_acc(ncols, fifths, tied):
    """need_acc per note of a staff bar (columns in time order): True /
    False as required_accidentals, or None with d["acc_skip"] (the reason)
    where the print can go either way: prints differ in whether an
    accidental in one voice holds for the other voice on the same staff,
    and a note tied in from the bar before carries no new sign (the
    manifest does not say which bar precedes which, so any tied note of
    that pitch anywhere in the manifest counts)."""
    st_s, st_v = {}, defaultdict(dict)
    for col in ncols:
        upd = []
        for d in col:
            if fifths is None:
                d["need_acc"], d["acc_skip"] = None, "accidental: key not given"
                continue
            k = (d["step"], d["octave"])
            base = key_alter(fifths, d["step"])
            ns = d["alter"] != st_s.get(k, base)
            nv = d["alter"] != st_v[d["voice"]].get(k, base)
            if ns != nv:
                d["need_acc"] = None
                d["acc_skip"] = "accidental: pitch altered in another voice"
            elif ns and k not in st_s and k + (d["alter"],) in tied:
                d["need_acc"] = None
                d["acc_skip"] = "accidental: note may be tied in"
            else:
                d["need_acc"] = ns
            upd.append((k, d["voice"], d["alter"]))
        for k, v, a in upd:
            st_s[k] = a
            st_v[v][k] = a


def manifest_page(gray, bars, model, tied):
    """All checks for the bars of ONE page image (whole page, any number of
    staves) -> ({bar id: result}, page statistics).

    Unlike check_bar, every note is paired with a head of its OWN: notes
    and detected heads are grouped into x columns, the columns aligned in
    order (align_shift), and inside a column the notes take the heads
    nearest to where their pitch belongs on the detected staff (clef from
    the manifest).  Two voices in unison share a head.  So chords and two
    voices on a staff get the phantom / missed / pitch / accidental checks;
    rhythm and ties are checked only in bars of one voice without chords,
    else listed in not_checked."""
    def unchecked(why, more=()):
        return {"checked": False, "flags": [], "flag_pos": [], "risk": None,
                "review": [], "not_checked": sorted({why, *more})}
    sp, _t = staffspace.estimate(gray)
    if not sp:
        return {b["id"]: unchecked("all: no staff lines found on the page")
                for b in bars}, {"staff_space": None}
    flat = flatten(gray, sp)
    sp = staffspace.estimate(flat)[0] or sp
    pred, cm = predict(model, flat, norm=True, conf=True)
    ink = flat < 200
    P = page_masks(pred, ink, sp, cm)
    rhythm_ok = model.out.out_channels > 13
    hc_, hcomp, hparts = split_heads(P, sp)
    ac_c, _st = components((pred == 4) & ink, 0.05 * sp * sp)
    bls = barlines(pred, ink, sp)
    staff = ((pred == 1) & ink).astype(np.uint8)
    wd = P["head_st"][:, 2][np.bincount(hcomp, minlength=len(P["head_st"]))
                            == 1] if len(hcomp) else []
    gap = float(np.clip(COL_GAP[0] * np.median(wd), COL_GAP[1] * sp,
                        COL_GAP[2] * sp)) if len(wd) else COL_GAP[3] * sp
    hgt, wid = gray.shape
    for b in bars:                       # positions off the image = none
        for d in b["notes"]:
            if d["x"] is not None and not (0 <= d["x"] < wid
                                           and 0 <= d["y"] < hgt):
                d["x"] = d["y"] = None
    allpos = [(d["x"], d["y"], k) for k, b in enumerate(bars)
              for d in b["notes"] if not d["rest"] and d["x"] is not None]
    work, claimed = [], set()
    for k, b in enumerate(bars):
        w = {"bar": b, "flags": [], "review": [], "nc": set(), "inb": []}
        work.append(w)
        notes = b["notes"]
        pit0 = [d for d in notes if not d["rest"]]
        pit = [d for d in pit0 if d["x"] is not None]
        anchors = pit or [d for d in notes if d["x"] is not None]
        if len(pit) < len(pit0):
            w["nc"].add(f"notes: {len(pit0) - len(pit)} without position")
        if any(d["rest"] for d in notes):
            w["nc"].add("rest: not verified")
        if not anchors:
            w["dead"] = "all: no note or rest position in the bar"
            continue
        xs = [d["x"] for d in anchors]
        lo, hi = min(xs), max(xs)
        ymed = float(np.median([d["y"] for d in anchors]))
        lines = staff_lines(staff, lo - 3 * sp, hi + 3 * sp, ymed, sp)
        ymid = float(lines[2]) if lines else ymed
        # bar extent: the barlines of this staff around the notes; without
        # one, towards the nearest note of another bar on this staff (3 to
        # 8 sp).  A head in two boxes is given to one bar below.
        row = [bl[0] for bl in bls
               if bl[1] - 1.5 * sp <= ymid <= bl[2] + 1.5 * sp]
        left = [x for x in row if lo - 12 * sp < x < lo - 0.3 * sp]
        right = [x for x in row if hi + 0.3 * sp < x < hi + 12 * sp]
        oth = [x for x, y, k2 in allpos
               if k2 != k and abs(y - ymid) <= 5 * sp]
        ol = [x for x in oth if x < lo]
        orr = [x for x in oth if x > hi]
        bx0 = max(left) if left else lo - min(8 * sp, max(
            3 * sp, lo - max(ol) - sp)) if ol else lo - 3 * sp
        bx1 = min(right) if right else hi + min(8 * sp, max(
            3 * sp, min(orr) - hi - sp)) if orr else hi + 3 * sp
        y0 = lines[0] - 3.5 * sp if lines else ymed - 4.5 * sp
        y1 = lines[4] + 3.5 * sp if lines else ymed + 4.5 * sp
        if pit:
            y0 = min(y0, min(d["y"] for d in pit) - sp)
            y1 = max(y1, max(d["y"] for d in pit) + sp)
        inb = [int(j) for j in np.flatnonzero(
            (hc_[:, 0] > bx0 + 0.3 * sp) & (hc_[:, 0] < bx1 - 0.3 * sp)
            & (hc_[:, 1] >= y0) & (hc_[:, 1] <= y1))]
        w.update(inb=inb, ymid=ymid)
        off = w["off"] = clef_offset_any(b["clef"])
        if pit and off is None:
            w["nc"].add(f"pitch: clef {b['clef']} not known")
        # note columns (a chord member stands in its main note's column)
        cx, last = [], None
        for d in pit:
            if not (d["chord"] and last is not None):
                last = d["x"]
            cx.append(last)
        ncols = [[pit[i] for i in c] for c in _columns(cx, gap)]
        nx = [float(np.median([d["x"] for d in c])) for c in ncols]
        hcols = [[inb[i] for i in c] for c in _columns(
            [hc_[j, 0] for j in inb], gap)]
        hxs = [float(np.mean([hc_[j, 0] for j in c])) for c in hcols]
        amap = align_shift(nx, hxs, sp) if ncols and hcols else {}
        if len(ncols) >= 2 and len(hcols) == len(ncols) and \
                len(amap) < len(ncols) and \
                max(abs(a - h) for a, h in zip(nx, hxs)) <= ORDER_MAX_DX * sp:
            amap = {i: i for i in range(len(ncols))}
        join_columns(ncols, nx, hcols, hxs, amap, 2 * gap)
        manifest_need_acc(ncols, b["key"], tied)
        alias, nostaff, anyL = {}, 0, lines is not None
        for ci, col in enumerate(ncols):
            if ci not in amap:
                w["flags"] += [("phantom_note", d["x"], d["y"]) for d in col]
                continue
            hs = hcols[amap[ci]]
            L = staff_lines(staff, nx[ci] - 3 * sp, nx[ci] + 3 * sp, ymid, sp)
            if L is None or (lines and abs(L[2] - lines[2]) > TILT_TOL * sp):
                L = lines                # the staff in this column, else
            anyL = anyL or L is not None  # the bar's
            exp = L is not None and off is not None
            unit = (L[4] - L[0]) / 8.0 if exp else float(sp)
            if L is None:
                nostaff += len(col)
            slots = {}                   # one slot per pitch: unisons share
            for d in col:
                if exp:
                    d["L"] = (float(L[4]), unit)
                    d["ye"] = L[4] - (diatonic(d) - off) * unit
                else:
                    d["ye"] = float(d["y"])
                slots.setdefault(diatonic(d), []).append(d)
            sl = [slots[k_] for k_ in sorted(slots, reverse=True)]
            sy = [float(np.mean([d["ye"] for d in s_])) for s_ in sl]
            hy = [float(hc_[j, 1]) for j in hs]
            m = pair_column(sy, hy, unit, PAIR_STEPS if exp else 1.5,
                            2.0 if exp else 3.0)
            rs = [i for i in range(len(sl)) if i not in m]
            rh = [j for j in range(len(hs)) if j not in m.values()]
            if exp and rs and rh:
                # a note whose head is elsewhere in the column: a wrong
                # pitch (pitch_odd / pitch_clef), not phantom + missed
                m2 = pair_column([sy[i] for i in rs], [hy[j] for j in rh],
                                 unit, 14.0, 8.0)
                m.update({rs[i]: rh[j] for i, j in m2.items()})
            taken = set(m.values())
            for i, s_ in enumerate(sl):
                if i not in m:
                    w["flags"] += [("phantom_note", d["x"], d["y"])
                                   for d in s_]
                    # a merged head in the column: the count of heads in
                    # it is the detector's guess
                    w["review"] += [("head_merged", hc_[j, 0], hc_[j, 1])
                                    for j in hs if hparts[j] > 1]
                    continue
                j = hs[m[i]]
                claimed.add(j)
                for d in s_:
                    d["hid"], d["comp"] = j, int(hcomp[j])
                    d["hx"], d["hy"] = float(hc_[j, 0]), float(hc_[j, 1])
                if len(s_) > 1:          # unison printed as two heads
                    for j2 in range(len(hs)):
                        if j2 not in taken and abs(hy[j2] - hy[m[i]]) \
                                <= 0.3 * sp:
                            taken.add(j2)
                            claimed.add(hs[j2])
                            alias[hs[j2]] = j
        paired = [d for d in pit if "hid" in d]
        if pit and off is not None and nostaff:
            w["nc"].add(f"pitch: staff lines not found ({nostaff} notes)")
        if not anyL and not paired:
            w["dead"] = "all: neither staff lines nor the bar's noteheads " \
                "found by the detector"
            continue
        # accidentals: each belongs to the nearest head column on its
        # right, there to the head nearest in y; one that other accidentals
        # push left (chords) may stand farther out
        acc, byhid = {}, defaultdict(list)
        for d in paired:
            byhid[d["hid"]].append(d)
        if len(ac_c) and inb:
            bh = hc_[inb]
            for ax, ay in ac_c:
                if not (bx0 < ax < bx1 and y0 <= ay <= y1):
                    continue
                dx = bh[:, 0] - ax
                dy = np.abs(bh[:, 1] - ay)
                cand = np.flatnonzero((dx >= 0.1 * sp) & (dx <= 4.5 * sp)
                                      & (dy <= 1.3 * sp))
                if not len(cand):
                    continue
                cand = cand[dx[cand] <= dx[cand].min() + 1.5 * sp]
                cand = cand[np.argsort(dy[cand], kind="stable")]
                j = cand[0]
                # between two heads a second apart the sign fits either (a
                # flat's centroid lies ~0.4 sp above its note): it is taken
                # for the head whose note the reading gives a sign, and
                # marked acc_amb
                amb = len(cand) > 1 and dy[cand[1]] - dy[j] < 0.5 * sp
                if amb:
                    want = [c for c in cand if dy[c] - dy[j] < 0.5 * sp
                            and any(d["need_acc"] for d in byhid.get(
                                alias.get(inb[c], inb[c]), ()))]
                    j = want[0] if len(want) == 1 else j
                far = 1.3 * sp * int((
                    (ac_c[:, 0] - ax > 0.3 * sp) & (ac_c[:, 0] - ax <= 3 * sp)
                    & (np.abs(ac_c[:, 1] - ay) <= 3.5 * sp)).sum())
                seen = dy[j] <= 1.0 * sp and \
                    0.3 * sp <= dx[j] <= 3.0 * sp + far
                core = not amb and dy[j] <= 0.7 * sp and \
                    0.5 * sp <= dx[j] <= 2.6 * sp + far
                a_ = acc.setdefault(alias.get(inb[j], inb[j]), [False, False])
                a_[0] |= bool(seen)
                a_[1] |= bool(core)
        for d in paired:
            a_ = acc.get(d["hid"])
            d["printed"] = bool(a_ and a_[0])
            if a_ and not a_[1]:
                d.setdefault("why", []).append("acc_amb")
            if d["need_acc"] is None:
                w["nc"].add(d["acc_skip"])
            elif d["need_acc"] and not d["printed"]:
                w["flags"].append(("missing_acc", d["hx"], d["hy"]))
            elif d["printed"] and not d["need_acc"]:
                w["flags"].append(("unread_acc", d["hx"], d["hy"]))
            if P["head_conf"][d["comp"]] < HEAD_CONF_MIN:
                d.setdefault("why", []).append("head_lowconf")
        # rhythm and ties: only where a head and its stem belong to one
        # note, i.e. one voice and no chords
        if pit0:
            nv = len({d["voice"] for d in pit0})
            no = "the model has no rhythm classes" if not rhythm_ok else \
                "two voices" if nv == 2 else f"{nv} voices" if nv > 2 else \
                "chords" if any(d["chord"] for d in pit0) else None
            if no is None:
                seq = [d for d in paired
                       if hparts[d["hid"]] == 1 and d["dur"] > 0]
                for d in seq:
                    d["hc"] = d["comp"]
                if len(seq) < len(pit0):
                    no = f"{len(pit0) - len(seq)} of {len(pit0)} notes " \
                        "without a head of their own"
                w["flags"] += rhythm_flags(seq, P, sp)
            if no:
                w["nc"] |= {"rhythm: " + no, "tie: " + no}

    # staff position of every paired head against its note's pitch, less
    # the page's sub-step bias (run_checks: per edition)
    meas = [(w, d) for w in work if "dead" not in w
            for d in w["bar"]["notes"] if "L" in d and "hid" in d]
    for w, d in meas:
        d["posf"] = (d["L"][0] - d["hy"]) / d["L"][1]
    res = [d["posf"] - (diatonic(d) - w["off"]) for w, d in meas]
    res = [r for r in res if abs(r) < 0.75]
    bias = float(np.median(res)) if len(res) >= BIAS_MIN_N else 0.0
    devs = defaultdict(dict)
    for w, d in meas:
        pos = diatonic(d) - w["off"]
        fr = d["posf"] - bias
        if abs(fr - round(fr)) > POS_AMB:
            d.setdefault("why", []).append("pos_amb")
        if hparts[d["hid"]] == 1 and not 0.5 < d["posf"] < 7.5 and \
                ledger_missing(pos, *ledger_marks(P, d["comp"], sp)):
            d.setdefault("why", []).append("ledger_missing")
        if pos != int(round(fr)):
            devs[id(w)][d["hid"]] = (pos - int(round(fr)), d["hx"], d["hy"])
    for w in work:
        dv = devs.get(id(w), {})
        cnt = defaultdict(int)
        for v, _x, _y in dv.values():
            cnt[v] += 1
        # as in run_checks: a clef / octave misread shifts >= 2 notes alike
        w["flags"] += [("pitch_step" if abs(v) == 1 else "pitch_clef"
                        if cnt[v] >= 2 else "pitch_odd", x, y)
                       for v, x, y in dv.values()]
    # heads no note of any bar took: missed_note in the nearest bar
    owner = {}
    for k, w in enumerate(work):
        if "dead" in w:
            continue
        for j in w["inb"]:
            dist = abs(hc_[j, 1] - w["ymid"])
            if j not in claimed and (j not in owner or dist < owner[j][0]):
                owner[j] = (dist, k)
    for j in sorted(owner):
        w = work[owner[j][1]]
        w["flags"].append(("missed_note", hc_[j, 0], hc_[j, 1]))
        if hparts[j] > 1:
            w["review"].append(("head_merged", hc_[j, 0], hc_[j, 1]))
        if P["head_conf"][hcomp[j]] < HEAD_CONF_MIN:
            w["review"].append(("head_lowconf", hc_[j, 0], hc_[j, 1]))

    out = {}
    rnd = lambda v: int(round(float(v)))
    for w in work:
        b = w["bar"]
        if "dead" in w:
            out[b["id"]] = unchecked(w["dead"], w["nc"])
            continue
        review = {(r, rnd(x), rnd(y)) for r, x, y in w["review"]} | {
            (r, rnd(d["hx"]), rnd(d["hy"])) for d in b["notes"] if "hx" in d
            for r in d.get("why", [])}
        flags = {(f, rnd(x), rnd(y)) for f, x, y in w["flags"]}
        risk = bar_risk({f[0] for f in flags}, {r[0] for r in review})
        if w["nc"]:
            risk = max(risk, P_PARTIAL)
        out[b["id"]] = {
            "checked": True, "flags": sorted({f[0] for f in flags}),
            "flag_pos": [{"flag": f, "x": x, "y": y} for f, x, y in
                         sorted(flags, key=lambda t: (t[1], t[2], t[0]))],
            "risk": round(float(risk), 4),
            "review": [{"reason": r, "x": x, "y": y} for r, x, y in
                       sorted(review, key=lambda t: (t[1], t[2], t[0]))],
            "not_checked": sorted(w["nc"])}
    inbars = {j for w in work for j in w["inb"]}
    stats = {"staff_space": round(float(sp), 4), "heads": int(len(hc_)),
             "head_components": int(len(P["head_c"])),
             "heads_in_bars": len(inbars),
             "heads_lowconf_in_bars": sum(
                 1 for j in inbars if P["head_conf"][hcomp[j]] < HEAD_CONF_MIN),
             "barlines": len(bls),
             "notes": sum(1 for b in bars for d in b["notes"]
                          if not d["rest"]),
             "notes_paired": sum(1 for b in bars for d in b["notes"]
                                 if "hid" in d),
             "position_bias": round(bias, 4)}
    return out, stats


def load_manifest(path):
    """[(image path as written, [bar dicts])] in manifest order; the bars
    of an image listed twice are checked together."""
    m = json.load(open(path, encoding="utf-8"))
    if m.get("version") != MANIFEST_VERSION:
        sys.exit(f"{path}: manifest version {m.get('version')!r}, "
                 f"expected {MANIFEST_VERSION}")
    pages, seen = {}, set()
    for pg in m["pages"]:
        bars = pages.setdefault(pg["image"], [])
        for b in pg["bars"]:
            if b["id"] in seen:
                sys.exit(f"{path}: bar id {b['id']!r} occurs twice")
            seen.add(b["id"])
            key = b.get("key")
            notes = []
            for n in b["notes"]:
                d = {"x": n.get("x"), "y": n.get("y"),
                     "rest": bool(n.get("rest")),
                     "chord": bool(n.get("chord")),
                     "voice": str(n.get("voice", "1")),
                     "dur": Fraction(str(n.get("dur") or 0)),
                     "tie": bool(n.get("tie")), "fifths": key}
                if d["x"] is None or d["y"] is None:
                    d["x"] = d["y"] = None
                if not d["rest"]:
                    d.update(step=n["step"], alter=int(n.get("alter") or 0),
                             octave=int(n["octave"]))
                notes.append(d)
            bars.append({"id": b["id"], "clef": b.get("clef"),
                         "key": None if key is None else int(key),
                         "notes": notes})
    return list(pages.items())


def run_manifest(path, out_path, model, model_name, log=print):
    """Generic mode: check every bar of a manifest (format: module
    docstring) and write one deterministic JSON: per bar id
    checked, flags (+ flag_pos: every flag with its place), risk, review
    (every reason with its place) and not_checked (what could not be
    checked and why).  Positions are pixels of the page image.  A bar that
    could not be checked has checked false and risk null; a bar with
    unchecked aspects never gets a risk below P_PARTIAL."""
    pages = load_manifest(path)
    base = os.path.dirname(os.path.abspath(path))
    tied = {(d["step"], d["octave"], d["alter"]) for _i, bars in pages
            for b in bars for d in b["notes"] if d["tie"] and not d["rest"]}
    res, stats = {}, []
    for image, bars in pages:
        gray = cv2.imread(os.path.join(base, image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            r, st = {b["id"]: {
                "checked": False, "flags": [], "flag_pos": [], "risk": None,
                "review": [], "not_checked": ["all: page image not readable"]}
                for b in bars}, {"staff_space": None}
        else:
            r, st = manifest_page(gray, bars, model, tied)
        res.update(r)
        stats.append({"image": image, "bars": len(bars)} | st)
        log(f"check {image}: {len(bars)} bars, "
            f"{sum(1 for v in r.values() if v['checked'])} checked, "
            f"{sum(1 for v in r.values() if v['flags'])} flagged, "
            f"{sum(1 for v in r.values() if v['review'])} with review "
            f"reasons; {st}", flush=True)
    # "risk" uses the BWV 248 constants (bar_risk): good for ordering the
    # review list, not yet probabilities for other sources
    doc = {"version": MANIFEST_VERSION, "model": model_name,
           **({"options": ["photo"]} if PHOTO_SPLIT else {}),
           "calibration": "bwv248", "limits": list(MANIFEST_LIMITS),
           "pages": stats, "bars": res}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, sort_keys=True, indent=1, ensure_ascii=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=checker_model())
    ap.add_argument("--mvts", default="1,5,12,23")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(WORK, "synth",
                                                  "homr_check"))
    ap.add_argument("--mdir", default=None,
                    help="production mode: one movement's work dir (has "
                         "omr/homr/<src>/<V>-NN.musicxml); writes "
                         "<--out or MDIR/check>/<reading>.flags.json")
    ap.add_argument("--mvt", type=int, default=None,
                    help="movement number for --mdir (default: dir name)")
    ap.add_argument("--src", default=None,
                    help="--mdir: only these sources (space/comma list, "
                         "e.g. 'bga2'); default all under omr/homr")
    ap.add_argument("--manifest", default=None,
                    help="generic mode: a manifest JSON of page images and "
                         "bars with note positions (any score, nothing of "
                         "the BWV layout); needs --out FILE (result JSON)")
    ap.add_argument("--photo", action="store_true",
                    help="--manifest: phone photos (tilted staffs, seconds "
                         "of two voices split); not a default")
    a = ap.parse_args()
    if a.manifest and a.out == ap.get_default("out"):
        ap.error("--manifest needs --out FILE")
    if a.photo and not a.manifest:
        ap.error("--photo only with --manifest")
    if a.photo:
        global TILT_TOL, PHOTO_SPLIT
        TILT_TOL, PHOTO_SPLIT = PHOTO_TILT_TOL, True
    torch.set_num_threads(a.threads)
    # torch's inter-op pool and OpenCV's pool default to every CPU of the
    # machine: several checks in parallel (farm, pipeline) oversubscribed it
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    # a bare file name (e.g. unet_det_N_v9gen2.pt, as omr-service passes it for
    # photo sources) is a model of WORK/synth/model, on the farm as locally
    a.model = ",".join(p if os.sep in p or os.path.exists(p)
                       else paths.model("synth", "model", p)
                       for p in a.model.split(",") if p)
    model = load_model(a.model)
    if a.manifest:
        run_manifest(a.manifest, a.out, model, ",".join(
            os.path.basename(p) for p in a.model.split(",") if p))
        return
    if a.mdir:
        nr = a.mvt or int(os.path.basename(os.path.normpath(a.mdir)))
        out = a.out if a.out != ap.get_default("out") else \
            os.path.join(a.mdir, "check")
        pipeline(a.mdir, nr, model, out,
                 srcs=a.src.replace(",", " ").split() if a.src else None)
        return
    os.makedirs(a.out, exist_ok=True)

    jobs = defaultdict(list)                 # page png -> bar readings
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
                for name, rd in b["readings"].items():
                    if "-homr-" not in name or rd is None:
                        continue
                    src = name.split("-")[0]
                    if src not in meas:
                        meas[src] = []
                        for f in sorted(glob.glob(
                                f"{mdir}/omr/homr/{src}/{voice}-*.musicxml")):
                            meas[src] += [(f[:-9] + ".png", m)
                                          for m in parse_measures(f)]
                    idx = maps.get(name, [None] * b["bar"])[b["bar"] - 1]
                    if idx is None or idx >= len(meas[src]):
                        continue
                    png, notes = meas[src][idx]
                    if not notes:
                        continue
                    notes = [dict(d) for d in notes]
                    required_accidentals(notes)
                    chk = b.get("checked")
                    jobs[png].append({
                        "mvt": mvt, "voice": voice, "bar": b["bar"],
                        "reading": name, "src": src, "notes": notes,
                        "homr": rd, "checked": chk,
                        "wrong": None if chk is None else rd != chk})
    print(f"{sum(map(len, jobs.values()))} bar readings on {len(jobs)} "
          "pages", flush=True)

    rows = run_checks(jobs, model)
    with open(os.path.join(a.out, "homr_check.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- validation against the checked truth ---------------------------
    def stats(rs, kinds):
        tp = fp = fn = tn = 0
        for r in rs:
            fl = any(f[0] in kinds for f in r["flags"])
            if r["wrong"] and fl:
                tp += 1
            elif r["wrong"]:
                fn += 1
            elif fl:
                fp += 1
            else:
                tn += 1
        n = tp + fp + fn + tn
        return {"n": n, "wrong": tp + fn, "flagged": tp + fp,
                "P": round(tp / (tp + fp), 3) if tp + fp else None,
                "R": round(tp / (tp + fn), 3) if tp + fn else None,
                "flag_rate": round((tp + fp) / n, 3) if n else None,
                "clean_flagged": round(fp / (fp + tn), 3) if fp + tn else None}
    ev = [r for r in rows if r["wrong"] is not None]
    lines = ["# E11a homr checker", "",
             f"Model `{a.model}`, movements {a.mvts}. A homr bar reading is "
             "*wrong* when it differs from the checked bar. P = share of "
             "flagged readings that are wrong; R = share of wrong readings "
             "flagged; clean flagged = false-alarm rate on correct readings.",
             "", "| edition | flags | readings | wrong | flagged | P | R | "
             "clean flagged |", "|---|---|---|---|---|---|---|---|"]
    report = {}
    for src in sorted({r["src"] for r in ev}) + ["ALL"]:
        rs = ev if src == "ALL" else [r for r in ev if r["src"] == src]
        for name, kinds in (("any", KINDS),
                            ("notes", ("missed_note", "phantom_note")),
                            ("accidentals", ("missing_acc", "unread_acc")),
                            ("pitch", ("pitch_step", "pitch_clef")),
                            ("RECOMMENDED", RECOMMENDED)):
            s = stats(rs, kinds)
            report[f"{src}/{name}"] = s
            if src == "ALL" or name == "RECOMMENDED":
                lines.append(f"| {src} | {name} | {s['n']} | {s['wrong']} | "
                             f"{s['flagged']} | {s['P']} | {s['R']} | "
                             f"{s['clean_flagged']} |")
    lines += ["", "Per flag kind (all editions): share of flagged readings "
              "that are wrong", ""]
    for kd in KINDS:
        s = stats(ev, (kd,))
        report[f"kind/{kd}"] = s
        lines.append(f"- {kd}: {s['flagged']} flagged, P {s['P']}, "
                     f"R {s['R']}")
    # ---- per-note accidental convention as a CORRECTION -----------------
    lines += ["", "## Old accidental convention (accidental applies to one "
              "note) applied to homr via detected printed accidentals", "",
              "| edition | readings re-spelled | changed | wrong->right | "
              "right->wrong | wrong before | wrong after |",
              "|---|---|---|---|---|---|---|"]
    for src in sorted({r["src"] for r in ev}):
        rs = [r for r in ev if r["src"] == src and r["per_note"]]
        ch = [r for r in rs if r["per_note"] != r["homr"]]
        fix = sum(1 for r in ch if r["wrong"] and r["per_note"] == r["checked"])
        brk = sum(1 for r in ch if not r["wrong"])
        wb = sum(1 for r in ev if r["src"] == src and r["wrong"])
        report[f"per_note/{src}"] = {"n": len(rs), "changed": len(ch),
                                     "fixed": fix, "broken": brk}
        lines.append(f"| {src} | {len(rs)} | {len(ch)} | {fix} | {brk} | "
                     f"{wb} | {wb - fix + brk} |")
    with open(os.path.join(a.out, "homr_check.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(a.out, "homr_check.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
