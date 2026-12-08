#!/usr/bin/env python3
"""E11c reader: training data = staff strips of detector class maps + tokens.

  gen    render synthetic pages: several one-line staves per page, each its
         own LilyPond \\score with exact token labels (reader_tokens).  Music is
         random (all keys/metres/clefs, beat patterns down to 64ths or free
         rhythm), or consecutive checked bars of BWV 248 movements OTHER
         than the held-out 1/5/12/23 and the three that share a chorale
         tune with them (9, 17, 64), set in a random clef, or two voices /
         chords on one staff (hymn and vocal-score style).  Accidentals are
         decided here (modern rule, sometimes with courtesy accidentals)
         and forced in LilyPond, so the "printed accidental" labels are
         exact.
  maps   degrade each page (clean/scan/photo/1bit/worn, random scale and
         tilt), run the detector (v5: its own 32 classes; or L+M: 17), find
         the staves in the detector's staff mask, straighten each and store
         it as a strip: one channel per class, 128 px high (8 px per staff
         space, staff centre +-8 spaces), uint8 coverage.  The reader
         therefore trains on maps PREDICTED by the detector on degraded
         pages, as it will see them on scans.
  stat   counts.

Everything is seeded per page (crc32 of seed/index): reruns give the same
pages and the same strips.

Usage:
  reader_data.py gen  --pages 2500 [--start 0] [--shard K/N] [--out DIR]
                    [--wide S] [--breve S] [--old19 S]
  reader_data.py maps [--shard K/N] [--variants 2] [--out DIR] [--threads 4]
                    [--det v5|lm] [--device cuda --amp --gpu-slots 2]

The data of reader v2 (30 Nov 2026; 8,100 pages, one degraded variant each):
  gen --start 0    --pages 6000
  gen --start 6000 --pages 1500 --wide 0.7
  gen --start 7500 --pages 600  --wide 0.4 --breve 0.45
  maps --variants 1                    (detector v5 on the GPU, bf16)
These pages were rendered before `render` pinned the text fonts (music-farm
30d3093): pages 0-1499 on a host where LilyPond set the lyrics in C059, the
rest on one that takes DejaVu Serif, as the pin does.  The labels do not
depend on the font, the pixels do: a rerun gives pages 1500-8099 again (if
the LilyPond and Ghostscript packages are the same), not pages 0-1499.  The
maps come from the GPU in bf16: a rerun there is not guaranteed to give the
same strips bit for bit; the strips of real pages (CPU, fp32) are.
The synthetic evaluation set is separate and reproducible: the pages with
index % 20 == 0 rendered again with the pinned fonts, maps on the CPU
(E11C_OUT=.../e11c2_val: gen --only-val with the three commands above,
maps --variants 1 --device cpu).
"""
import argparse
import json
import os
import random
import sys
import tempfile
import zlib
from fractions import Fraction

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEMEINFREI = os.path.normpath(os.path.join(HERE, ".."))
WORK = os.environ.get("E11C_WORK") or os.path.normpath(
    os.path.join(GEMEINFREI, "..", "..", "..", "work"))
# reader v2 data (v1, the prototype of 29 Nov, lives in synth/e11c)
OUT = os.environ.get("E11C_OUT") or os.path.join(WORK, "synth", "e11c2")

from . import reader_tokens as T  # noqa: E402

HELDOUT = {1, 5, 12, 23}
# no training text from these either: the soprano of 9 and 17 is the tune of
# 23, the soprano of 64 the tune of 5 (interval sequences 95 / 95 / 86 %
# alike), so their bars would leak held-out bars
TUNE_SHARED = {9, 17, 64}
PX_SP = 8                  # strip resolution: px per staff space
HALF_SP = 8                # strip covers staff centre +- this many spaces
STRIP_H = 2 * HALF_SP * PX_SP
MAX_W = 2048               # strips wider than this are not used for training
LY_LETTERS = "cdefgab"
MAJOR = {-7: "ces", -6: "ges", -5: "des", -4: "aes", -3: "ees", -2: "bes",
         -1: "f", 0: "c", 1: "g", 2: "d", 3: "a", 4: "e", 5: "b", 6: "fis",
         7: "cis"}
MINOR = {-7: "aes", -6: "ees", -5: "bes", -4: "f", -3: "c", -2: "g",
         -1: "d", 0: "a", 1: "e", 2: "b", 3: "fis", 4: "cis", 5: "gis",
         6: "dis", 7: "ais"}
TIMES = [("4/4", 4), ("3/4", 3), ("2/4", 2), ("2/2", 4), ("3/2", 6),
         ("3/8", 1.5), ("6/8", 3), ("9/8", 4.5), ("12/8", 6), ("6/4", 6),
         ("4/2", 8)]
TIME_W = [5, 3, 2, 2, 1, 2.5, 2, 0.5, 1, 0.6, 0.4]
CLEF_W = {"treble": 4, "bass": 3, "alto": 2, "tenor": 2, "soprano": 3,
          "treble_8": 2}
SYLL = ("ka la me ri do sa ne to lu mi re fa so ti ber ge wal den un der "
        "ho he lie be glo ri a in ex cel sis de o et pax jauch zet froh "
        "lok ket auf prei set die ta ge").split()
ADV = {0: 7.5, 1: 6.0, 2: 4.5, 4: 3.4, 8: 2.8, 16: 2.3, 32: 2.0, 64: 1.9}

# beat patterns: lists of (value, dots, tup); weights for slow/medium/fast
SIMPLE = [
    ([(4, 0, 0)], (6, 4, 2)),
    ([(8, 0, 0)] * 2, (3, 6, 4)),
    ([(16, 0, 0)] * 4, (0.3, 2, 6)),
    ([(8, 0, 0), (16, 0, 0), (16, 0, 0)], (0.3, 2, 3)),
    ([(16, 0, 0), (16, 0, 0), (8, 0, 0)], (0.3, 2, 3)),
    ([(8, 1, 0), (16, 0, 0)], (1, 2, 2)),
    ([(16, 0, 0), (8, 1, 0)], (0.1, 0.3, 0.3)),
    ([(16, 0, 0), (8, 0, 0), (16, 0, 0)], (0.1, 0.4, 0.6)),
    ([(8, 0, 3)] * 3, (0.3, 0.6, 0.6)),
    ([(32, 0, 0)] * 8, (0, 0.1, 0.5)),
    ([(16, 0, 0), (32, 0, 0), (32, 0, 0), (8, 0, 0)], (0, 0.2, 0.5)),
    ([(8, 0, 0), (32, 0, 0), (32, 0, 0), (32, 0, 0), (32, 0, 0)],
     (0, 0.1, 0.4)),
]
SPAN2 = [([(2, 0, 0)], (6, 3, 1)), ([(4, 1, 0), (8, 0, 0)], (3, 3, 1.5))]
COMPOUND = [
    ([(4, 1, 0)], (5, 3, 1)),
    ([(8, 0, 0)] * 3, (4, 6, 4)),
    ([(4, 0, 0), (8, 0, 0)], (3, 3, 2)),
    ([(8, 0, 0), (4, 0, 0)], (0.5, 1, 1)),
    ([(16, 0, 0)] * 6, (0.2, 1.5, 5)),
    ([(8, 1, 0), (16, 0, 0), (8, 0, 0)], (1, 2, 2)),
    ([(8, 0, 0), (16, 0, 0), (16, 0, 0), (8, 0, 0)], (0.2, 1.5, 3)),
    ([(16, 0, 0), (16, 0, 0), (8, 0, 0), (8, 0, 0)], (0.2, 1.5, 3)),
    ([(8, 0, 0), (8, 0, 0), (16, 0, 0), (16, 0, 0)], (0.2, 1.5, 3)),
    ([(8, 0, 0), (32, 0, 0), (32, 0, 0), (32, 0, 0), (32, 0, 0),
      (8, 0, 0)], (0, 0.2, 0.8)),
]


# patterns of one eighth (half a beat), down to 64ths
EIGHTH = [
    ([(8, 0, 0)], (6, 5, 3)),
    ([(16, 0, 0)] * 2, (1, 4, 5)),
    ([(16, 1, 0), (32, 0, 0)], (0.2, 1, 1.5)),
    ([(32, 0, 0), (16, 1, 0)], (0, 0.15, 0.3)),
    ([(32, 0, 0)] * 4, (0, 0.5, 2)),
    ([(16, 0, 0), (32, 0, 0), (32, 0, 0)], (0.1, 1, 2)),
    ([(32, 0, 0), (32, 0, 0), (16, 0, 0)], (0.1, 1, 2)),
    ([(16, 1, 0), (64, 0, 0), (64, 0, 0)], (0.1, 0.9, 1.6)),
    ([(32, 0, 0), (32, 0, 0), (32, 0, 0), (64, 0, 0), (64, 0, 0)],
     (0, 0.1, 0.5)),
    ([(32, 1, 0), (64, 0, 0)] * 2, (0, 0.1, 0.4)),
    ([(32, 0, 0), (64, 0, 0), (64, 0, 0)] * 2, (0, 0.1, 0.4)),
    ([(16, 0, 0)] + [(64, 0, 0)] * 4, (0, 0.1, 0.4)),
    ([(64, 0, 0)] * 8, (0, 0.03, 0.2)),
]
SPAN2E = [                                  # two eighths
    ([(4, 0, 0)], (4, 3, 1.5)),
    ([(8, 1, 0), (16, 0, 0)], (1, 2, 2)),
    ([(8, 1, 0), (32, 0, 0), (32, 0, 0)], (0.2, 0.6, 1)),
    ([(16, 0, 0), (8, 0, 0), (16, 0, 0)], (0.1, 0.5, 0.6)),
]


def eighths(rng, n, dens):
    """n eighths from the EIGHTH / SPAN2E tables."""
    out = []
    i = 0
    while i < n:
        if n - i >= 3 and i % 3 == 0 and rng.random() < (0.3, 0.12, 0.04)[dens]:
            out.append((4, 1, 0))
            i += 3
        elif n - i >= 2 and rng.random() < (0.5, 0.3, 0.15)[dens]:
            out += pick(rng, SPAN2E, dens)
            i += 2
        else:
            out += pick(rng, EIGHTH, dens)
            i += 1
    return out


def ly_dur(value, dots=0):
    return ("\\breve" if value == T.BREVE else str(value)) + "." * dots


def pick(rng, table, dens):
    return rng.choices([p for p, _w in table],
                       [w[dens] for _p, w in table])[0]


def rhythm_bar(rng, time, bar_q, dens, free):
    """[(value, dots, tup), ...] filling one bar."""
    if free:
        left = Fraction(bar_q).limit_denominator(8)
        out = []
        pool = [(1, 4), (2, 2), (4, 1), (8, Fraction(1, 2)),
                (16, Fraction(1, 4)), (32, Fraction(1, 8)),
                (64, Fraction(1, 16))]
        w = [0.3, 1.2, 3, 3 + 3 * dens, 1 + 2 * dens, 0.2 + 0.6 * dens,
             0.05 + 0.2 * dens]
        left = Fraction(bar_q).limit_denominator(16)
        while left > 0:
            cand = [(v, q, wt) for (v, q), wt in zip(pool, w) if q <= left]
            v, q, _ = rng.choices(cand, [c[2] for c in cand])[0]
            if q * Fraction(3, 2) <= left and 2 <= v <= 16 and \
                    rng.random() < 0.18:
                out.append((v, 1, 0))
                left -= q * Fraction(3, 2)
            else:
                out.append((v, 0, 0))
                left -= q
        return out
    out = []
    num, den = (int(x) for x in time.split("/"))
    if den == 8:                           # compound beats of a dotted quarter
        if rng.random() < 0.5:
            return eighths(rng, num, dens)
        for _ in range(num // 3):
            out += pick(rng, COMPOUND, dens)
        return out
    beats = int(bar_q)
    i = 0
    while i < beats:
        left = beats - i
        r = rng.random()
        slow = (0.5, 0.25, 0.1)[dens]
        if BREVE_SHARE and left >= 8 and i == 0 and \
                rng.random() < (0.45, 0.35, 0.25)[dens]:
            out.append((T.BREVE, 0, 0))
            i += 8
        elif left >= 4 and i == 0 and r < slow * 0.4:
            out.append((1, 0, 0))
            i += 4
        elif left >= 3 and i == 0 and r < slow * 0.7:
            out.append((2, 1, 0))
            i += 3
        elif left >= 2 and i % 2 == 0 and r < slow * 1.6:
            out += pick(rng, SPAN2, dens)
            i += 2
        elif rng.random() < (0.0, 0.08, 0.25)[dens]:
            out += eighths(rng, 2, dens)
            i += 1
        else:
            out += pick(rng, SIMPLE, dens)
            i += 1
    return out


def random_staff(rng):
    """Random music for one staff: (clef, key, minor, time, bar_q, notes)
    with notes = event dicts (kind note/rest/bar; d, alter for notes)."""
    time, bar_q = rng.choices(TIMES, TIME_W)[0]
    if BREVE_SHARE and rng.random() < BREVE_SHARE:
        time, bar_q = "4/2", 8
    key = rng.randint(-7, 7) if rng.random() < 0.35 else rng.randint(-4, 4)
    minor = rng.random() < 0.4
    clef = rng.choices(list(CLEF_W), list(CLEF_W.values()))[0]
    centre = T.CLEF_BOTTOM[clef] + 4
    spread = rng.choice([4, 5, 6, 6, 8])
    kalt = T.key_alter(key)
    dens = rng.choice([0, 1, 1, 2])
    free = rng.random() < 0.25
    p_rest = rng.choice([0.03, 0.08, 0.2])
    p_barrest = rng.choice([0, 0, 0.1, 0.35])
    chroma = rng.choice([0.02, 0.08, 0.2])
    step = centre + rng.randint(-2, 2)

    def bar():
        nonlocal step
        if rng.random() < p_barrest:
            return [{"kind": "rest", "value": 1, "full": True}]
        ev = []
        for v, dots, tup in rhythm_bar(rng, time, bar_q, dens, free):
            if not tup and rng.random() < p_rest:
                ev.append({"kind": "rest", "value": v, "dots": dots})
                continue
            jump = rng.choices([0, 1, 2, 3, 4, 5, 7],
                               [1.5, 6, 3, 1.5, 1, 0.5, 0.4])[0]
            s = step + jump * rng.choice([-1, 1])
            if s < centre - spread or s > centre + spread:
                s = step - (s - step)
            step = max(centre - spread, min(centre + spread, s))
            alt = kalt[T.LETTERS[step % 7]]
            if rng.random() < chroma:
                alt = max(-2, min(2, rng.choices(
                    [alt + 1, alt - 1, 0], [2, 2, 1])[0]))
            ev.append({"kind": "note", "d": step, "alter": alt, "value": v,
                       "dots": dots, "tup": tup,
                       "tie": rng.random() < 0.05})
        return ev
    return clef, key, minor, time, Fraction(bar_q).limit_denominator(8), bar


_BWV = None


def bwv_index():
    """[(nr, voice, key, time, bar_q, [measure events])] of the checked
    voices outside the held-out movements."""
    global _BWV
    if _BWV is None:
        mv = json.load(open(os.path.join(GEMEINFREI, "movements.json")))
        _BWV = []
        for nr in range(1, 65):
            cfg = mv.get(str(nr)) or {}
            if nr in HELDOUT or nr in TUNE_SHARED or "time" not in cfg:
                continue
            try:
                num, den = (int(x) for x in cfg["time"].split("/"))
            except ValueError:
                continue
            if cfg["time"] not in T.TIMES:
                continue
            for v in "SATB":
                p = os.path.join(GEMEINFREI, "data", f"{nr:02d}", "voices",
                                 f"{v}.json")
                if os.path.exists(p):
                    mm = json.load(open(p))["measures"]
                    _BWV.append((nr, v, int(cfg.get("key", 0)), cfg["time"],
                                 Fraction(4 * num, den), mm))
    return _BWV


def spell(midi, key):
    """MIDI -> (diatonic number, alteration), in-key spelling first."""
    kalt = T.key_alter(key)
    pc = midi % 12
    for i, l in enumerate(T.LETTERS):
        if (T.SEMI[i] + kalt[l]) % 12 == pc:
            a = kalt[l]
            break
    else:
        if pc in T.SEMI:
            i, a = T.SEMI.index(pc), 0
        elif key >= 0:
            i, a = T.SEMI.index(pc - 1), 1
        else:
            i, a = T.SEMI.index(pc + 1), -1
    o = (midi - a - T.SEMI[i]) // 12 - 1
    return o * 7 + i, a


def split_dur(q):
    """Quarters -> (value, dots, tup) or None."""
    for v in ([T.BREVE] if BREVE_SHARE else []) + T.VALUES:
        for dots in (0, 1, 2):
            if T.quarters(v, dots) == q:
                return v, dots, 0
        if T.quarters(v, 0, 3) == q:
            return v, 0, 3
    return None


def bwv_bar(mm, key, bar_q):
    """One checked measure -> event dicts, or None when it cannot be
    written as it stands (odd lengths, loose tuplet notes)."""
    if sum(Fraction(e[2]) for e in mm) != bar_q:
        return None
    if all(e[1] is None for e in mm):
        return [{"kind": "rest", "value": 1, "full": True}]
    ev = []
    for e in mm:
        sd = split_dur(Fraction(e[2]))
        if sd is None:
            return None
        v, dots, tup = sd
        if e[1] is None:
            ev.append({"kind": "rest", "value": v, "dots": dots, "tup": tup})
        else:
            d, a = spell(e[1], key)
            ev.append({"kind": "note", "d": d, "alter": a, "value": v,
                       "dots": dots, "tup": tup, "tie": bool(e[3]),
                       "ferm": bool(e[5]) if len(e) > 5 else False})
    i = 0                                  # tuplets: three equal in a row
    while i < len(ev):
        if ev[i].get("tup"):
            grp = ev[i:i + 3]
            if len(grp) < 3 or any(g.get("tup") != 3 or
                                   g["value"] != ev[i]["value"] or
                                   g["kind"] != "note" for g in grp):
                return None
            i += 3
        else:
            i += 1
    return ev


def bwv_staff(rng):
    idx = bwv_index()
    nr, v, key, time, bar_q, mm = rng.choice(idx)
    clef = rng.choices(list(CLEF_W), list(CLEF_W.values()))[0]
    start = rng.randrange(len(mm))
    ds = sorted(spell(e[1], key)[0] for m2 in mm[start:start + 8]
                for e in m2 if e[1] is not None)
    med = ds[len(ds) // 2] if ds else T.CLEF_BOTTOM[clef] + 4
    shift = 7 * round((T.CLEF_BOTTOM[clef] + 4 - med) / 7)
    state = {"i": start}

    def bar():
        if state["i"] >= len(mm):
            return None
        ev = bwv_bar(mm[state["i"]], key, bar_q)
        state["i"] += 1
        if ev is None:
            return None
        for e in ev:
            if e["kind"] == "note":
                e["d"] += shift
        return ev
    return clef, key, False, time, bar_q, bar, f"bwv{nr}{v}"


def est_width(ev, lyrics):
    w = 0.0
    for e in ev:
        if e["kind"] == "bar":
            w += 1.5
        elif e.get("full"):
            w += 6
        else:
            w += ADV[e["value"]] + 0.6 * e.get("dots", 0)
            if e.get("acc") is not None:
                w += 1.0
    return w * (1.2 if lyrics else 1.0)


def fix_ties(ev):
    """A tie needs a following note: give it the same pitch, else drop it."""
    notes = [e for e in ev if e["kind"] != "bar"]
    for a, b in zip(notes, notes[1:] + [None]):
        if a["kind"] == "note" and a.get("tie"):
            if b is None or b["kind"] != "note" or a.get("tup") or \
                    b.get("tup"):
                a["tie"] = False
            else:
                b["d"], b["alter"], b["cont"] = a["d"], a["alter"], True


def set_accidentals(ev, key, clef, courtesy, rng):
    """Printed accidentals (modern rule) and staff positions."""
    kalt = T.key_alter(key)
    bottom = T.CLEF_BOTTOM[clef]
    state, prev = {}, {}
    for e in ev:
        if e["kind"] == "bar":
            prev, state = state, {}
            continue
        if e["kind"] != "note":
            continue
        d = e["d"]
        e["pos"] = d - bottom
        e["acc"] = None
        if e.get("cont"):
            continue
        exp = state.get(d, kalt[T.LETTERS[d % 7]])
        if e["alter"] != exp:
            e["acc"] = e["alter"]
        elif courtesy and d not in state and d in prev and \
                prev[d] != e["alter"] and rng.random() < 0.7:
            e["acc"] = e["alter"]          # courtesy accidental
        state[d] = e["alter"]


def ly_pitch(d, alter):
    o = d // 7
    acc = {2: "isis", 1: "is", 0: "", -1: "es", -2: "eses"}[alter]
    return LY_LETTERS[d % 7] + acc + ("'" * (o - 3) if o >= 3
                                      else "," * (3 - o))


def ly_rest_full(bar_q):
    table = {Fraction(4): "R1", Fraction(3): "R2.", Fraction(2): "R2",
             Fraction(6): "R1.", Fraction(3, 2): "R4.",
             Fraction(9, 2): "R1*9/8", Fraction(8): "R1*2"}
    return table.get(bar_q, "R1*%d/%d" % (bar_q.numerator,
                                          4 * bar_q.denominator))


def decorate(ev, rng, beams, opts):
    """Beams, slurs, articulations: LilyPond text suffixes per event."""
    notes = [e for e in ev if e["kind"] != "bar"]
    for e in notes:
        e["post"] = ""
    if beams == "vocal":
        i = 0
        while i < len(ev):
            e = ev[i]
            run = []
            j = i
            while j < len(ev) and ev[j]["kind"] == "note" and \
                    ev[j]["value"] >= 8 and not ev[j].get("tup"):
                run.append(ev[j])
                j += 1
            if len(run) >= 2 and rng.random() < 0.55:
                n = rng.randint(2, min(6, len(run)))
                run[0]["post"] += "["
                run[n - 1]["post"] += "]"
                if rng.random() < 0.6 and not any(r.get("tie") for r in
                                                  run[:n]):
                    run[0]["post"] += "("
                    run[n - 1]["post"] += ")"
                    for r in run[:n]:
                        r["slurred"] = True
                i += n
            else:
                i = max(j, i + 1)
    open_slur = 0
    for k, e in enumerate(notes):
        if e["kind"] != "note":
            continue
        if open_slur:
            open_slur -= 1
            if open_slur == 0:
                e["post"] += ")"
        elif not e.get("slurred") and rng.random() < opts["slur"] and \
                k + 3 < len(notes) and all(
                    n["kind"] == "note" and not n.get("slurred")
                    for n in notes[k + 1:k + 4]):
            e["post"] += "("
            open_slur = rng.randint(1, 3)
        if rng.random() < opts["artic"]:
            e["post"] += rng.choice(["-.", "->", "--", "\\staccato"])
        if rng.random() < opts["orn"]:
            e["post"] += rng.choice(["\\trill", "\\mordent", "\\prall"])
        if e.get("ferm") or rng.random() < opts["ferm"]:
            e["ferm"] = True
            e["post"] += "\\fermata"
        if rng.random() < opts["dyn"]:
            e["post"] += rng.choice(["\\pp", "\\p", "\\mf", "\\f", "\\ff"])
        if rng.random() < opts["text"]:
            e["post"] += "^\\markup { \\italic \"%s\" }" % rng.choice(
                ["solo", "tutti", "dolce", "cresc.", "Viol.", "ten."])


def ly_music(ev, bar_q):
    out = []
    i = 0
    while i < len(ev):
        e = ev[i]
        if e["kind"] == "bar":
            out.append("|")
            i += 1
            continue
        if e.get("full"):
            out.append(ly_rest_full(bar_q))
            i += 1
            continue

        def one(e):
            dur = ly_dur(e["value"], e.get("dots", 0))
            if e["kind"] == "rest":
                return "r" + dur
            p = ly_pitch(e["d"], e["alter"])
            pre = "" if e["acc"] is not None else "\\once \\omit Accidental "
            trem = ":%d" % e["trem"] if e.get("trem") else ""
            return (pre + p + ("!" if e["acc"] is not None else "") + dur
                    + trem + e.get("post", "") + ("~" if e.get("tie") else ""))
        if e.get("tup"):
            out.append("\\tuplet 3/2 { %s }" % " ".join(
                one(x) for x in ev[i:i + 3]))
            i += 3
        else:
            out.append(one(e))
            i += 1
    return " ".join(out)


# ------------------------------------------------- two voices on one staff

def _rhythm_plain(rng, time, bar_q, dens, free):
    """rhythm_bar without triplets (two-voice staves have none)."""
    for _ in range(8):
        r = rhythm_bar(rng, time, bar_q, dens, free)
        if not any(t for _v, _d, t in r):
            return r
    return rhythm_bar(rng, time, bar_q, dens, True)


def two_voice_staff(rng):
    """Random music for a staff with two voices and/or chords:
    (clef, key, minor, time, bar_q, bar) where bar() gives the bar's events
    in token order.  Events carry voice (0 = both: a chord, one voice, a
    shared rest; 1 upper, 2 lower), on (onset in the bar), heads [[d,
    alter], ...] from the bottom up for notes."""
    time, bar_q = rng.choices(TIMES, TIME_W)[0]
    if BREVE_SHARE and rng.random() < BREVE_SHARE:
        time, bar_q = "4/2", 8
    bar_q = Fraction(bar_q).limit_denominator(8)
    key = rng.randint(-7, 7) if rng.random() < 0.25 else rng.randint(-4, 4)
    minor = rng.random() < 0.4
    clef = rng.choices(["treble", "bass", "treble_8", "alto", "tenor",
                        "soprano"], [10, 8, 1, 0.5, 0.3, 0.3])[0]
    centre = T.CLEF_BOTTOM[clef] + 4
    kalt = T.key_alter(key)
    dens = rng.choice([0, 0, 1, 1, 2])
    p_rest = rng.choice([0.02, 0.06, 0.15])
    chroma = rng.choice([0.02, 0.06, 0.15])
    # staff styles: hymn (two voices, mostly the same rhythm), counterpoint
    # (two voices, own rhythms), chords (one stem), mixed
    style = rng.choices(["hymn", "counter", "chords", "mixed"],
                        [4, 3, 2, 2])[0]
    # free rhythm (values in any order) only where one stem carries all
    free = style == "chords" and rng.random() < 0.2
    tex_w = {"hymn": {"homo": 8, "indep": 1.5, "chord": 0.3, "single": 0.5,
                      "rest": 0.3},
             "counter": {"homo": 2, "indep": 7, "chord": 0.2, "single": 0.6,
                         "rest": 0.3},
             "chords": {"homo": 0.3, "indep": 0.3, "chord": 8, "single": 1.5,
                        "rest": 0.4},
             "mixed": {"homo": 3, "indep": 3, "chord": 3, "single": 1.5,
                       "rest": 0.4}}[style]
    merge_rest = rng.choice([0.2, 0.7, 0.95])
    st = {"s1": centre + rng.randint(0, 3), "s2": centre - rng.randint(1, 4)}

    def alt_of(d):
        alt = kalt[T.LETTERS[d % 7]]
        if rng.random() < chroma:
            alt = max(-2, min(2, rng.choices([alt + 1, alt - 1, 0],
                                             [2, 2, 1])[0]))
        return alt

    def walk(key_, lo, hi):
        jump = rng.choices([0, 1, 2, 3, 4, 5], [1.5, 6, 3, 1.5, 0.8, 0.4])[0]
        s = st[key_] + jump * rng.choice([-1, 1])
        if s < lo or s > hi:
            s = st[key_] - (s - st[key_])
        st[key_] = max(lo, min(hi, s))
        return st[key_]

    def voice_events(rh, voice):
        ev, on = [], Fraction(0)
        for v, dots, _t in rh:
            du = T.quarters(v, dots)
            ev.append({"kind": "rest" if rng.random() < p_rest else "note",
                       "value": v, "dots": dots, "tup": 0, "voice": voice,
                       "on": on, "dur": du})
            on += du
        return ev

    def bar():
        tex = rng.choices(list(tex_w), list(tex_w.values()))[0]
        if tex == "rest":
            return [{"kind": "rest", "value": 1, "full": True, "voice": 0,
                     "on": Fraction(0), "dur": bar_q}]
        r1 = _rhythm_plain(rng, time, bar_q, dens, free)
        if tex in ("chord", "single"):
            ev = voice_events(r1, 0)
            for e in ev:
                if e["kind"] != "note":
                    continue
                top = walk("s1", centre - 3, centre + 7)
                n = 1 if tex == "single" or rng.random() < 0.12 else \
                    rng.choices([2, 3, 4], [7, 2.5, 0.5])[0]
                ds = [top]
                while len(ds) < n:
                    step = rng.choices([1, 2, 3, 4, 5, 7],
                                       [0.6, 5, 3, 2, 2, 1])[0]
                    ds.append(ds[-1] - step)
                e["heads"] = [[d, alt_of(d)] for d in sorted(ds)]
                e["tie"] = rng.random() < 0.04
            return ev
        if tex == "homo":
            r2 = r1
        else:
            r2 = _rhythm_plain(rng, time, bar_q, max(0, dens - rng.choice(
                [0, 1, 1])), free)
            if rng.random() < 0.5:
                r1, r2 = r2, r1
        e1, e2 = voice_events(r1, 1), voice_events(r2, 2)
        if tex == "homo":                  # rests fall together
            for a, b in zip(e1, e2):
                b["kind"] = a["kind"]
        for e in e1:
            if e["kind"] == "note":
                d = walk("s1", centre - 2, centre + 7)
                e["heads"] = [[d, alt_of(d)]]
                e["tie"] = rng.random() < 0.04
        for e in e2:
            if e["kind"] != "note":
                continue
            # below every upper note that sounds with it
            over = [u["heads"][0][0] for u in e1 if u["kind"] == "note" and
                    u["on"] < e["on"] + e["dur"] and
                    e["on"] < u["on"] + u["dur"]]
            hi = min(over) - 1 if over else centre + 3
            if tex == "homo" and over and rng.random() < 0.75:
                d = over[0] - rng.choices([1, 2, 3, 4, 5, 7],
                                          [0.5, 5, 2, 1.5, 4, 0.8])[0]
                st["s2"] = d
            else:
                d = min(hi, walk("s2", centre - 8, centre + 3))
                st["s2"] = d
            e["heads"] = [[d, alt_of(d)]]
            e["tie"] = rng.random() < 0.04
        # rests of the two voices at one onset with one value: one rest
        by = {(e["on"], e["value"], e["dots"]): e for e in e2
              if e["kind"] == "rest"}
        ev = []
        for e in e1:
            o = by.get((e["on"], e["value"], e["dots"]))
            if e["kind"] == "rest" and o is not None and \
                    rng.random() < merge_rest:
                e["voice"] = 0
                o["drop"] = True
            ev.append(e)
        ev += [e for e in e2 if not e.get("drop")]
        ev.sort(key=lambda e: (e["on"], e["voice"]))
        return ev
    return clef, key, minor, time, bar_q, bar


def fix_ties2(ev):
    """A tie needs a following note of the same voice mark with as many
    heads: it gets the same pitches; else the tie is dropped."""
    line = {1: [], 2: []}                  # the events each voice passes
    for e in ev:
        if e["kind"] == "bar":
            continue
        for v in ((e["voice"],) if e["voice"] else (1, 2)):
            line[v].append(e)
    nxt = {}
    for v in (1, 2):
        for a, b in zip(line[v], line[v][1:] + [None]):
            nxt.setdefault(id(a), []).append(b)
    for e in ev:
        if e["kind"] != "note" or not e.get("tie"):
            continue
        bs = nxt.get(id(e), [])
        b = bs[0]
        if b is None or any(x is not b for x in bs) or b["kind"] != "note" \
                or b["voice"] != e["voice"] or b.get("cont") or \
                len(b["heads"]) != len(e["heads"]):
            e["tie"] = False
        else:
            b["heads"] = [list(h) for h in e["heads"]]
            b["cont"] = True
    last = {}
    for e in ev:
        if e["kind"] != "bar":
            for v in ((e["voice"],) if e["voice"] else (1, 2)):
                last[v] = e
    for e in last.values():
        if e.get("tie"):
            e["tie"] = False


def set_accidentals2(ev, key, clef, courtesy, rng):
    """Printed accidentals for chords and two voices: one state per staff
    position and bar for both voices, in token order.  Rewrites heads to
    (pos, printed accidental or None) and keeps (d, alter) in e["pitch"]."""
    kalt = T.key_alter(key)
    bottom = T.CLEF_BOTTOM[clef]
    state, prev = {}, {}
    for e in ev:
        if e["kind"] == "bar":
            prev, state = state, {}
            continue
        if e["kind"] != "note":
            continue
        e["pitch"] = [tuple(h) for h in e["heads"]]
        heads = []
        for d, alter in e["pitch"]:
            acc = None
            if not e.get("cont"):
                exp = state.get(d, kalt[T.LETTERS[d % 7]])
                if alter != exp:
                    acc = alter
                elif courtesy and d not in state and d in prev and \
                        prev[d] != alter and rng.random() < 0.7:
                    acc = alter
                state[d] = alter
            heads.append((d - bottom, acc))
        e["heads"] = heads
        e["pos"], e["acc"] = heads[0]


def ly_music2(ev, bar_q, rng, opts):
    """Two LilyPond streams (upper, lower) for the events of
    two_voice_staff: events of both voices are set as one voice in the
    upper stream, with a spacer in the lower."""
    s1, s2 = [], []

    def one(e):
        dur = ly_dur(e["value"], e.get("dots", 0))
        if e["kind"] == "rest":
            return "r" + dur
        hs = []
        for (d, alter), (_pos, acc) in zip(e["pitch"], e["heads"]):
            if acc is None:
                hs.append("\\tweak Accidental.stencil ##f "
                          + ly_pitch(d, alter))
            else:
                hs.append(ly_pitch(d, alter) + "!")
        body = hs[0] if len(hs) == 1 else "<" + " ".join(hs) + ">"
        post = ""
        if e.get("ferm"):
            post += "\\fermata"
        if rng.random() < opts["artic"]:
            post += rng.choice(["-.", "->", "--"])
        if rng.random() < opts["dyn"] and e["voice"] != 2:
            post += rng.choice(["\\pp", "\\p", "\\mf", "\\f", "\\ff"])
        return body + dur + post + ("~" if e.get("tie") else "")

    for e in ev:
        if e["kind"] == "bar":
            s1.append("|")
            s2.append("|")
        elif e.get("full"):
            full = ly_rest_full(bar_q)
            s1.append("\\oneVoice " + full + " \\voiceOne")
            s2.append("s" + full[1:])
        elif e["voice"] == 0:
            s1.append("\\oneVoice " + one(e) + " \\voiceOne")
            s2.append("s" + ly_dur(e["value"], e.get("dots", 0)))
        elif e["voice"] == 1:
            s1.append(one(e))
        else:
            s2.append(one(e))
    return " ".join(s1), " ".join(s2)


def est_width2(ev, lyrics):
    """Width estimate: the denser voice of every bar."""
    w = 0.0
    bar = {1: 0.0, 2: 0.0}
    for e in ev:
        if e["kind"] == "bar":
            w += 1.5 + max(bar.values())
            bar = {1: 0.0, 2: 0.0}
            continue
        if e.get("full"):
            a = 6.0
        else:
            a = ADV[e["value"]] + 0.6 * e.get("dots", 0)
            if e["kind"] == "note":
                a += 0.9 * sum(1 for _p, acc in e["heads"]
                               if acc is not None)
        for v in ((e["voice"],) if e["voice"] else (1, 2)):
            bar[v] += a
    w += max(bar.values())
    return w * (1.3 if lyrics else 1.12)


def build_staff2(rng, k, size):
    """One staff with two voices / chords: (ly score text, label dict)."""
    clef, key, minor, time, bar_q, bar = two_voice_staff(rng)
    lyrics = rng.random() < 0.5
    target = rng.uniform(70, 200)
    stretch = rng.uniform(0.9, 1.45)
    if WIDE_SHARE and rng.random() < WIDE_SHARE:
        stretch = rng.uniform(1.5, 3.4)    # vocal-score spacing
        target = rng.uniform(110, 230)
    show_time = rng.random() < 0.25
    courtesy = rng.random() < 0.15
    ev = []
    nb = 0
    while nb < 10:
        b = bar()
        cand = ev + b + [{"kind": "bar"}]
        trial = [dict(e) for e in cand]
        for e in trial:
            if e["kind"] == "note":
                e["heads"] = [(0, None)] * len(e["heads"])
        if nb >= 1 and (12 + est_width2(trial, lyrics)) * stretch > target:
            break
        ev = cand
        nb += 1
    fix_ties2(ev)
    set_accidentals2(ev, key, clef, courtesy, rng)
    opts = {"artic": rng.choice([0, 0, 0.05, 0.15]),
            "dyn": rng.choice([0, 0.03]),
            "ferm": rng.choice([0, 0.02, 0.04])}
    for e in ev:
        if e["kind"] == "note" and rng.random() < opts["ferm"]:
            e["ferm"] = True
    width = max(40.0, min(230.0, (12 + abs(key) + est_width2(ev, lyrics))
                          * stretch))
    head = ['\\clef "%s"' % clef,
            "\\key %s \\%s" % ((MINOR if minor else MAJOR)[key],
                               "minor" if minor else "major"),
            "\\time %s" % time]
    if rng.random() < 0.3:
        head.insert(2, "\\numericTimeSignature")
    beams = rng.choices(["auto", "off"], [6, 4])[0]
    m1, m2 = ly_music2(ev, bar_q, rng, opts)
    off = "\\autoBeamOff " if beams == "off" else ""
    voice = ('\\new Voice = "v%d" { %s %s\\voiceOne %s } '
             '\\new Voice { %s\\voiceTwo %s }'
             % (k, " ".join(head), off, m1, off, m2))
    if lyrics:
        n = sum(1 for e in ev if e["kind"] == "note" and e["voice"] != 2
                and not e.get("cont"))
        syl = []
        for _ in range(n):
            syl.append(rng.choice(SYLL))
            if rng.random() < 0.3:
                syl.append("--")
        if not syl:
            syl = ["la"]
        if syl[-1] == "--":
            syl.pop()
        voice += ' \\new Lyrics \\lyricsto "v%d" { %s }' % (k, " ".join(syl))
    staff_ov, voice_ov = style_overrides(rng, show_time)
    label = {"clef": clef, "key": key, "time": time,
             "time_shown": show_time, "bars": nb, "src": "two",
             "width_sp": round(width, 1), "beams": beams,
             "hist": bool(voice_ov), "lyrics": lyrics,
             "tokens": T.staff_tokens(
                 clef, key, time if show_time else None, ev, ctx=time)}
    return score_text(voice, width, size, staff_ov, voice_ov), label


def style_overrides(rng, show_time):
    """Engraving style of a staff: (Staff overrides, Voice overrides).
    About half the staves get the look of old engravings: thick staff and
    bar lines, heavy beams close together or far apart, large heads."""
    hist = rng.random() < 0.55
    u = rng.uniform
    fs = round(u(0.0, 0.6), 2)
    staff_ov = voice_ov = ""
    if hist:
        staff_ov = ("\\override StaffSymbol.thickness = #%.2f "
                    "\\override Accidental.font-size = #%.2f "
                    "\\override BarLine.hair-thickness = #%.2f "
                    % (u(1.0, 2.6), fs * u(0.5, 1.0), u(1.9, 3.2)))
        voice_ov = ("\\override Beam.beam-thickness = #%.3f "
                    "\\override Beam.length-fraction = #%.3f "
                    "\\override Stem.thickness = #%.2f "
                    "\\override Slur.thickness = #%.2f "
                    "\\override Tie.thickness = #%.2f "
                    "\\override NoteHead.font-size = #%.2f "
                    % (u(0.42, 0.85), u(0.72, 1.15), u(1.3, 2.0),
                       u(1.2, 2.6), u(1.2, 2.6), fs))
    if not show_time:
        staff_ov += "\\omit TimeSignature "
    return staff_ov, voice_ov


def score_text(voice, width, size, staff_ov, voice_ov):
    return ('\\score {\n  \\new Staff << %s >>\n'
            '  \\layout { line-width = %.1f\\pt ragged-right = ##f '
            'indent = 0\n'
            '    \\context { \\Score \\remove "Bar_number_engraver" '
            '\\override NonMusicalPaperColumn.line-break-permission = ##f }\n'
            '    \\context { \\Staff %s }\n    \\context { \\Voice %s }\n'
            '  }\n}\n' % (voice, width * size / 4, staff_ov, voice_ov))


TWO_VOICE_SHARE = 0.28
# gen --wide S: this share of the staves is spaced 1.5 to 3.4 times as wide
# as LilyPond would set them, as the voice staves of vocal scores and full
# scores are (the piano or the orchestra sets the width there).  0 for the
# pages 0-5999 of reader v2, 0.7 for its pages 6000-7499: the Ricordi vocal
# score of Vivaldi's Gloria has 25-30 staff spaces per bar, more than any
# staff of the first 6000 pages.
WIDE_SHARE = 0.0
# gen --breve S: this share of the staves stands in 4/2 with breves (a
# breve fills the bar; from BWV 248 bars a breve is taken too).  0 for the
# pages 0-7499 of reader v2 (they have no breve), 0.45 for its pages
# 7500-8099: homr reads the final breve of Vivaldi's Gloria Nr. 12 as a
# whole note in every source.
BREVE_SHARE = 0.0
# gen --old19 S: this share of the one-voice staves gets the rhythm notation of
# 19th-century engravings as the Requiem's Breitkopf full score prints it (log
# 1-2 Dec): stem tremolo (1-3 strokes; LilyPond c4:16) on eighths, quarters,
# halves and wholes, labelled as written (homr's MusicXML and the work-bars
# give the written value, not the repeated notes), the old quarter rest (a
# mirrored eighth rest: LilyPond's "classical" rest style) and straight flags.
# 0 for every set up to reader v4: then no random number is drawn for it and
# the pages are the same bytes as before.
OLD19_SHARE = 0.0
TREM_OF = {8: [16, 16, 32], 4: [8, 16, 16, 16, 32], 2: [8, 16, 16, 16, 32],
           1: [8, 16, 16, 32]}


def old19(ev, rng):
    """Stem tremolo on some notes of a staff (mutates ev); the overrides of
    the old rest and flag style; the number of tremolo notes."""
    p = rng.uniform(0.2, 0.8)
    n = 0
    for e in ev:
        if e["kind"] == "note" and not e.get("tup") and not e.get("full") \
                and e.get("value") in TREM_OF and rng.random() < p \
                * (0.4 if e["value"] == 8 else 1.0):
            e["trem"] = rng.choice(TREM_OF[e["value"]])
            n += 1
    ov = ""
    if rng.random() < 0.8:
        ov += "\\override Rest.style = #'classical "
    if rng.random() < 0.4:
        ov += "\\override Flag.stencil = #old-straight-flag "
    return ov, n


def build_staff(rng, k, size):
    """One staff: (ly score text, label dict)."""
    if rng.random() < TWO_VOICE_SHARE:
        return build_staff2(rng, k, size)
    src = "random"
    if rng.random() < 0.45 and bwv_index():
        clef, key, minor, time, bar_q, bar, src = bwv_staff(rng)
    else:
        clef, key, minor, time, bar_q, bar = random_staff(rng)
    lyrics = rng.random() < 0.55
    target = rng.uniform(70, 200)
    stretch = rng.uniform(0.85, 1.45)
    if WIDE_SHARE and rng.random() < WIDE_SHARE:
        stretch = rng.uniform(1.5, 3.4)    # vocal-score spacing
        target = rng.uniform(110, 230)
    show_time = rng.random() < 0.25
    ev = []
    nb = 0
    while nb < 10:
        b = bar()
        if b is None:
            break
        cand = ev + b + [{"kind": "bar"}]
        if nb >= 1 and (12 + est_width(cand, lyrics)) * stretch > target:
            break
        ev = cand
        nb += 1
    if nb == 0:
        return None
    fix_ties(ev)
    last = [e for e in ev if e["kind"] != "bar"][-1]
    if last.get("tie"):
        last["tie"] = False
    set_accidentals(ev, key, clef, rng.random() < 0.15, rng)
    beams = rng.choices(["auto", "off", "vocal"], [3, 2, 5])[0]
    opts = {"slur": rng.choice([0, 0.05, 0.12]),
            "artic": rng.choice([0, 0, 0.08, 0.25]),
            "orn": rng.choice([0, 0.03]),
            "ferm": rng.choice([0, 0.02, 0.04]),
            "dyn": rng.choice([0, 0.03]), "text": rng.choice([0, 0.02])}
    decorate(ev, rng, beams, opts)
    old_ov, n_trem = "", None
    if OLD19_SHARE and rng.random() < OLD19_SHARE:
        old_ov, n_trem = old19(ev, rng)
    width = max(40.0, min(230.0, (12 + abs(key) + est_width(ev, lyrics))
                          * stretch))
    head = ['\\clef "%s"' % clef,
            "\\key %s \\%s" % ((MINOR if minor else MAJOR)[key],
                               "minor" if minor else "major"),
            "\\time %s" % time]
    if rng.random() < 0.3:
        head.insert(2, "\\numericTimeSignature")
    if beams != "auto":
        head.append("\\autoBeamOff")
    voice = '\\new Voice = "v%d" { %s %s }' % (k, " ".join(head),
                                               ly_music(ev, bar_q))
    if lyrics:
        n = sum(1 for e in ev if e["kind"] == "note")
        syl = []
        for _ in range(n):
            syl.append(rng.choice(SYLL))
            if rng.random() < 0.3:
                syl.append("--")
        if not syl:
            syl = ["la"]
        if syl[-1] == "--":
            syl.pop()
        voice += ' \\new Lyrics \\lyricsto "v%d" { %s }' % (k, " ".join(syl))
    staff_ov, voice_ov = style_overrides(rng, show_time)
    hist = bool(voice_ov)
    voice_ov += old_ov
    label = {"clef": clef, "key": key, "time": time,
             "time_shown": show_time, "bars": nb, "src": src,
             "width_sp": round(width, 1), "beams": beams,
             "hist": hist, "lyrics": lyrics,
             **({"old19": {"tremolo_notes": n_trem,
                           "classical_rest": "classical" in old_ov,
                           "straight_flag": "straight" in old_ov}}
                if n_trem is not None else {}),
             "tokens": T.staff_tokens(
                 clef, key, time if show_time else None, ev, ctx=time)}
    return score_text(voice, width, size, staff_ov, voice_ov), label


def build_page(seed, idx, staves=8):
    rng = random.Random(zlib.crc32(f"{seed}/{idx}".encode()))
    size = rng.choice([26, 27, 28, 29, 30])
    scores, labels = [], []
    tries = 0
    while len(scores) < staves and tries < 40:
        tries += 1
        s = build_staff(rng, len(scores), size)
        if s:
            scores.append(s[0])
            labels.append(s[1])
    wmax = max(l["width_sp"] for l in labels) * size / 4 / 72 * 2.54
    ly = ('\\version "2.24"\n#(set-global-staff-size %d)\n'
          '\\header { tagline = ##f }\n'
          '\\paper { indent = 0\\cm left-margin = 1\\cm right-margin = 1\\cm\n'
          '  paper-width = %.2f\\cm paper-height = 62\\cm\n'
          '  ragged-bottom = ##t ragged-last-bottom = ##t\n'
          '  score-system-spacing.basic-distance = #%d\n'
          '  score-system-spacing.minimum-distance = #%d\n'
          '  print-page-number = ##f }\n%s'
          % (size, wmax + 2.5, rng.randint(14, 20), 13, "\n".join(scores)))
    return ly, {"page": idx, "staff_size": size, "staves": labels}


def pinned_fonts():
    """The fontconfig file of the music-farm lilypond engine (text in
    DejaVu on every host; without it LilyPond takes C059, TeX Gyre Schola
    or DejaVu Serif, whichever a host has, and the lyrics get other
    widths).  E11C_FONTCONFIG names it; else the installed engine file or
    the one in the music-farm checkout next to this repository; "" when
    none is there (the host's fonts are used then)."""
    for f in (os.environ.get("E11C_FONTCONFIG"),
              "/usr/share/music-farm/engines/lilypond-fonts.xml",
              os.path.normpath(os.path.join(
                  GEMEINFREI, "..", "..", "..", "music-farm", "engines",
                  "lilypond-fonts.xml"))):
        if f and os.path.exists(f):
            return f
    return ""


def render(ly, td, name, dpi=200):
    """LilyPond -> grey page image (pages stacked), or None."""
    import subprocess
    path = os.path.join(td, name)
    with open(path + ".ly", "w") as f:
        f.write(ly)
    env = dict(os.environ)
    fc = pinned_fonts()
    if fc:
        env["FONTCONFIG_FILE"] = fc
    r = subprocess.run(["lilypond", "-dno-point-and-click", "-o", path,
                        path + ".ly"], capture_output=True, text=True,
                       env=env)
    if r.returncode != 0 or not os.path.exists(path + ".pdf"):
        return None, (r.stderr or "")[-400:]
    subprocess.run(["pdftoppm", "-png", "-gray", "-r", str(dpi),
                    path + ".pdf", path], check=True, capture_output=True)
    pngs = sorted(p for p in os.listdir(td)
                  if p.startswith(name + "-") and p.endswith(".png"))
    if len(pngs) != 1:
        return None, "pages: %d" % len(pngs)
    g = cv2.imread(os.path.join(td, pngs[0]), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(g < 250)
    if not len(ys):
        return None, "empty"
    return g[max(0, ys.min() - 30):ys.max() + 30,
             max(0, xs.min() - 30):xs.max() + 30], ""


# ---------------------------------------------------------------- strips

def _bands(staff, sp, spaces=6):
    """Row profiles (share of columns with staff ink) of vertical bands
    about `spaces` staff spaces wide: narrow, so a tilt of 2 degrees smears
    a line by only 0.2 spaces."""
    H, W = staff.shape
    bw = max(24, int(round(spaces * sp)))
    nb = max(1, int(round(W / bw)))
    edges = np.linspace(0, W, nb + 1).astype(int)
    r = max(1, int(round(0.2 * sp)))
    ker = np.ones(2 * r + 1, np.float32)
    profs = []
    for b in range(nb):
        prof = staff[:, edges[b]:edges[b + 1]].mean(1).astype(np.float32)
        # a tilted line spreads over neighbouring rows: sum them up
        profs.append(np.minimum(1.0, np.convolve(prof, ker, mode="same")))
    return edges, profs


def _comb(mx, sp):
    """Per top-line row y: (sum, min) of the profile on five lines sp apart."""
    offs = [int(round(k * sp)) for k in range(5)]
    n = len(mx) - offs[-1]
    if n <= 0:
        return None, None
    lines = np.stack([mx[o:o + n] for o in offs])
    return lines.sum(0), lines.min(0)


def refine_sp(staff, sp):
    """Staff space refined on the mask.  Narrow bands (3 spaces, so a tilt
    hardly smears the lines) and a narrow row window make the five-line comb
    respond only when its spacing fits; the answer is the centre of the
    spacings that respond best.  (A spacing a few percent off lets the comb
    lock onto four lines and a wrong fifth: staves come out one space off.)"""
    H, W = staff.shape
    bw = max(16, int(round(3 * sp)))
    nb = max(1, W // bw)
    r = max(1, int(round(0.1 * sp)))
    ker = np.ones(2 * r + 1, np.float32)
    profs = []
    for b in range(nb):
        prof = staff[:, b * bw:(b + 1) * bw].mean(1).astype(np.float32)
        if prof.max() > 0.5:
            profs.append(np.minimum(1.0, np.convolve(prof, ker, mode="same")))
    if not profs:
        return sp
    P = np.stack(profs, 1)                 # [H, bands]
    cand = np.arange(0.85 * sp, 1.2 * sp, 0.1)
    score = []
    for s in cand:
        offs = [int(round(k * s)) for k in range(5)]
        n = H - offs[-1]
        if n <= 0:
            score.append(0.0)
            continue
        mn = np.stack([P[o:o + n] for o in offs]).min(0)
        score.append(float(mn.max(0).sum()))
    score = np.array(score)
    if score.max() <= 0:
        return sp
    good = score >= 0.97 * score.max()
    return float((cand[good] * score[good]).sum() / score[good].sum())


def find_staves(staff, sp):
    """Staves in a boolean staff-line mask: [(x0, x1, xs, ycs, y)] top to
    bottom, where ycs is the staff centre at the columns xs.  A comb of five
    lines `sp` apart is matched to each band's row profile, the matches are
    chained across bands, and a robust line through each chain removes
    bands that locked onto a neighbouring line."""
    H, W = staff.shape
    edges, profs = _bands(staff, sp)
    nb = len(profs)
    tracks = []                            # each: list of (band, yc)
    for b, mx in enumerate(profs):
        resp, mn = _comb(mx, sp)
        if resp is None:
            continue
        # a sixth line one space above or below is not a staff
        pad = int(round(sp))
        out_l = np.zeros_like(resp)
        out_l[pad:] += mx[:len(resp) - pad]
        o5 = int(round(5 * sp))
        m5 = mx[o5:o5 + len(resp)]
        out_l[:len(m5)] += m5
        score = resp - out_l
        cand = np.flatnonzero((resp >= 2.5) & (mn >= 0.3))
        peaks = []
        for y in cand[np.argsort(-score[cand], kind="stable")]:
            if all(abs(y - p) > 3 * sp for p in peaks):
                # centre of the plateau of equal scores around y
                lo = hi = y
                while lo - 1 >= 0 and score[lo - 1] >= score[y] - 1e-3:
                    lo -= 1
                while hi + 1 < len(score) and score[hi + 1] >= score[y] - 1e-3:
                    hi += 1
                peaks.append((lo + hi) / 2.0)
        for y in sorted(peaks):
            yc = y + 2 * sp
            best, bd = None, 1.3 * sp
            for t in tracks:
                tb, ty = t[-1]
                if tb != b and b - tb <= 4 and abs(ty - yc) < bd:
                    best, bd = t, abs(ty - yc)
            if best is not None:
                best.append((b, yc))
            else:
                tracks.append([(b, yc)])
    out = []
    cols = np.arange(W)
    for t in tracks:
        if len(t) < min(3, nb):
            continue
        xs = np.array([(edges[b] + edges[b + 1]) / 2 for b, _ in t])
        ys = np.array([y for _, y in t], np.float64)
        # robust line (median of pairwise slopes), then drop the outliers
        if len(xs) >= 4:
            i, j = np.triu_indices(len(xs), 1)
            far = (xs[j] - xs[i]) > 0.25 * (xs[-1] - xs[0])
            slope = float(np.median((ys[j] - ys[i])[far] / (xs[j] - xs[i])[far]))
        else:
            slope = 0.0
        icpt = float(np.median(ys - slope * xs))
        res = ys - (slope * xs + icpt)
        keep = np.abs(res) < 0.4 * sp
        if keep.sum() < min(3, nb):
            continue
        xk, rk = xs[keep], res[keep]
        if len(rk) >= 5:                   # smooth the bow
            rk = np.convolve(np.r_[rk[0], rk, rk[-1]], [0.25, 0.5, 0.25],
                             mode="valid")
        yc = slope * cols + icpt + np.interp(cols, xk, rk)
        rows = (yc[None, :] + np.arange(-int(2.6 * sp), int(2.6 * sp) + 1)
                [:, None]).round().astype(int).clip(0, H - 1)
        cnt = staff[rows, cols[None, :]].sum(0)
        pos = cnt[cnt > 0]
        if len(pos) < 4 * sp:
            continue
        on = np.flatnonzero(cnt >= 0.5 * np.median(pos))
        if len(on) < 4 * sp:
            continue
        # longest stretch without a gap of more than 6 spaces (a clef or a
        # dense beam group hides the lines for a few spaces)
        gaps = np.flatnonzero(np.diff(on) > 6 * sp)
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps, len(on) - 1]
        i = int(np.argmax(on[ends] - on[starts]))
        x0, x1 = int(on[starts[i]]), int(on[ends[i]])
        if x1 - x0 < 8 * sp:
            continue
        out.append((x0, x1, cols[::8].astype(np.float32),
                    yc[::8].astype(np.float32),
                    float(np.median(yc[x0:x1]))))
    out.sort(key=lambda s: s[4])
    uniq = []                              # one staff per vertical position
    for s in out:
        if uniq and abs(s[4] - uniq[-1][4]) < 3 * sp and \
                min(s[1], uniq[-1][1]) > max(s[0], uniq[-1][0]):
            if s[1] - s[0] > uniq[-1][1] - uniq[-1][0]:
                uniq[-1] = s
        else:
            uniq.append(s)
    return uniq


def _strip_check(maps, lo, hi):
    w = maps.shape[2]
    cs = []
    for a, b in ((0.03, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8),
                 (0.8, 0.97)):
        prof = maps[1][:, int(w * a):int(w * b)].astype(np.float32).mean(1)
        p = prof.copy()
        p[:lo] = 0
        p[hi:] = 0
        ys = []
        for _ in range(5):
            y = int(p.argmax())
            if p[y] < 20:
                break
            lo_, hi_ = max(0, y - 2), min(len(prof), y + 3)
            wgt = prof[lo_:hi_]
            ys.append(float((np.arange(lo_, hi_) * wgt).sum() / wgt.sum()))
            p[max(0, y - 3):y + 4] = 0
        ys.sort()
        if len(ys) == 5 and abs((ys[4] - ys[0]) / 4 - PX_SP) < 1.0:
            cs.append(ys[2])
        else:
            cs.append(None)
    seen = [c for c in cs if c is not None]
    mid = STRIP_H / 2 + 0.5
    return len(seen) >= 3 and all(abs(c - mid) <= 3 for c in seen), cs


def strip_check(maps):
    """Is the staff where a strip should have it?  In five stretches along
    the strip the five line rows are located in the staff channel; returns
    (ok, centres): ok when every readable stretch has its middle line within
    3 px of the strip's centre row and at least three stretches are
    readable.  Where the whole strip height fails, the line rows are looked
    for again within 3.5 staff spaces of the centre only: on tightly set
    scores (the Requiem's 12 staffs a page) the lines of the neighbouring
    staffs lie in the strip and are as strong as the staff's own, so the
    five strongest rows were not its five lines (reader v4, 1 Dec 2026: 246
    of 395 Requiem strips failed for that reason)."""
    ok, cs = _strip_check(maps, 0, maps.shape[1])
    if ok:
        return ok, cs
    mid = STRIP_H // 2
    win = int(3.5 * PX_SP)
    ok2, cs2 = _strip_check(maps, mid - win, mid + win + 1)
    return (ok2, cs2) if ok2 else (ok, cs)


def strip(cls, gray, st, sp, pad=1.5, K=17):
    """Straightened strip of one staff: (maps uint8 [K, 128, W], grey
    uint8 [128, W]) at PX_SP px per staff space; K = the detector's number
    of classes (17, or 32 for labels v5)."""
    x0, x1, xs, ys, _ = st
    H, W = cls.shape
    a = max(0, int(x0 - pad * sp))
    b = min(W, int(x1 + pad * sp))
    cols = np.arange(a, b)
    yc = np.interp(cols, xs, ys)
    hh = int(round(HALF_SP * sp))
    rows = (yc[None, :] + np.arange(-hh, hh)[:, None]).round().astype(int)
    inside = (rows >= 0) & (rows < H)
    rows = rows.clip(0, H - 1)
    c = np.where(inside, cls[rows, cols[None, :]], 0)
    g = np.where(inside, gray[rows, cols[None, :]], 255).astype(np.uint8)
    w_out = max(8, int(round((b - a) / sp * PX_SP)))
    maps = np.empty((K, STRIP_H, w_out), np.uint8)
    for k in range(K):
        m = (c == k).astype(np.float32)
        maps[k] = np.clip(cv2.resize(m, (w_out, STRIP_H),
                                     interpolation=cv2.INTER_AREA) * 255 + 0.5,
                          0, 255)
    gs = cv2.resize(g, (w_out, STRIP_H), interpolation=cv2.INTER_AREA)
    return maps, gs


def predict_dev(model, gray, device="cpu", tile=768, overlap=128, batch=6,
                amp=False):
    """detector.predict(norm=True) on any device, tiles in batches:
    same normalization, tiling and tent blending; returns the class map."""
    import torch
    import torch.nn.functional as F
    from . import staffspace
    g, f = staffspace.normalize(gray)
    h, w = g.shape
    x = torch.from_numpy((g.astype(np.float32) / 255 - 0.5) * 2).to(device)
    if h <= tile and w <= tile:
        lo = model(x[None, None])[0]
    else:
        K = model.out.out_channels
        acc = torch.zeros(K, h, w, device=device)
        wsum = torch.zeros(1, h, w, device=device)
        st = tile - overlap
        ys = sorted(set(list(range(0, max(1, h - tile), st))
                        + [max(0, h - tile)]))
        xs = sorted(set(list(range(0, max(1, w - tile), st))
                        + [max(0, w - tile)]))
        ramp = lambda n: torch.minimum(
            torch.arange(n) + 1.0,
            torch.arange(n, 0, -1).float()).clamp(max=overlap / 2).to(device)
        jobs = [(y0, x0) for y0 in ys for x0 in xs]
        th, tw = min(tile, h), min(tile, w)
        wt = ramp(th)[:, None] * ramp(tw)[None, :]
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            # always a full batch: one tensor shape, one convolution plan
            full = part + [part[-1]] * (batch - len(part))
            t = torch.stack([x[y0:y0 + th, x0:x0 + tw] for y0, x0 in full])
            if amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = model(t[:, None]).float()
            else:
                lo = model(t[:, None])
            for (y0, x0), l in zip(part, lo):
                acc[:, y0:y0 + th, x0:x0 + tw] += l * wt
                wsum[:, y0:y0 + th, x0:x0 + tw] += wt
        acc /= wsum
        del wsum
        lo = acc
    if f != 1.0:
        # argmax of the logits resized to the page, eight classes at a time
        # (bilinear resizing is per channel, so this equals resizing all
        # classes at once; it needs a quarter of the memory with 32 classes)
        best = idx = None
        for c0 in range(0, lo.shape[0], 8):
            part = F.interpolate(lo[None, c0:c0 + 8], size=gray.shape,
                                 mode="bilinear", align_corners=False)[0]
            v, i = part.max(0)
            del part
            if best is None:
                best, idx = v, i
            else:
                up = v > best              # ties keep the lower class id
                best = torch.where(up, v, best)
                idx = torch.where(up, i + c0, idx)
        out = idx.to("cpu").numpy().astype(np.uint8)
        del best, idx
    else:
        out = lo.argmax(0).to("cpu").numpy().astype(np.uint8)
    if str(device).startswith("cuda"):
        del lo, x
        torch.cuda.empty_cache()           # several processes share the card
    return out


class GpuSlot:
    """One of n slots on the GPU, shared by the map processes through lock
    files: the detector needs 2-4 GB for a page but only a third of a
    process's time, so more processes than fit at once can take turns."""

    def __init__(self, n, where):
        self.n, self.where, self.f = n, where, None

    def __enter__(self):
        import fcntl
        import time
        if self.n <= 0:
            return self
        while True:
            for k in range(self.n):
                f = open(os.path.join(self.where, f".gpu-slot-{k}"), "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.f = f
                    return self
                except OSError:
                    f.close()
            time.sleep(0.05)

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.close()                 # releases the lock
            self.f = None


def page_strips(model, gray, device="cpu", amp=False, batch=6, slot=None):
    """Detector + staff finder on a page -> (sp, class map,
    [(staff, maps, grey)])."""
    from . import staffspace
    sp, _t = staffspace.estimate(gray)
    sp = sp or 20.0
    if slot is not None:
        with slot:
            cls = predict_dev(model, gray, device, amp=amp, batch=batch)
    else:
        cls = predict_dev(model, gray, device, amp=amp, batch=batch)
    staff = cls == 1
    sp = refine_sp(staff, sp)
    sts = find_staves(staff, sp)
    K = model.out.out_channels
    return sp, cls, [(s,) + strip(cls, gray, s, sp, K=K) for s in sts]


V5_MODEL = os.path.join(WORK, "synth", "model", "unet_det_N_v5.pt")
VARIANTS = ["clean", "scan", "photo", "1bit", "1bitworn", "1bitphoto"]
VAR_W = [0.15, 0.2, 0.2, 0.2, 0.15, 0.1]


def degrade_page(gray, var, rng):
    from .detector_train import apply_1bit, apply_worn
    sys.path.insert(0, os.environ.get("E11C_DEGRADE") or os.path.normpath(
        os.path.join(GEMEINFREI, "..", "..", "..", "sheetscan", "bench")))
    import degrade
    f = rng.uniform(0.8, 1.08)
    if var == "scan":
        f *= 1.3                           # degrade.scan goes to 150 dpi
    g = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.4 and var != "photo":
        ang = rng.uniform(-0.8, 0.8)
        h, w = g.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR,
                           borderValue=255)
    drng = np.random.default_rng(rng.randrange(2 ** 31))
    if var in ("scan", "photo"):
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        o = degrade.photo(bgr, drng) if var == "photo" \
            else degrade.scan(bgr, drng)
        g = o if o.ndim == 2 else cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
    elif var == "1bit":
        g = apply_1bit(g, rng)
    elif var == "1bitphoto":
        g = apply_1bit(g, rng, dirty=True)
    elif var == "1bitworn":
        g = apply_worn(g, rng)
    return g


def cmd_gen(a):
    global WIDE_SHARE, BREVE_SHARE, OLD19_SHARE
    WIDE_SHARE, BREVE_SHARE, OLD19_SHARE = a.wide, a.breve, a.old19
    k, n = (int(x) for x in a.shard.split("/"))
    pdir = os.path.join(a.out, "pages")
    os.makedirs(pdir, exist_ok=True)
    lab = open(os.path.join(a.out, f"labels-{k}of{n}.jsonl"), "a")
    ok = bad = 0
    with tempfile.TemporaryDirectory() as td:
        for idx in range(a.start, a.start + a.pages):
            if idx % n != k or (a.only_val and idx % 20):
                continue
            png = os.path.join(pdir, f"p{idx:05d}.png")
            if os.path.exists(png):
                continue
            ly, label = build_page(a.seed, idx, a.staves)
            img, err = render(ly, td, f"p{idx:05d}")
            for f in os.listdir(td):
                if f.endswith((".pdf", ".png")):
                    os.remove(os.path.join(td, f))
            if img is None:
                bad += 1
                print("fail", idx, err.replace("\n", " ")[-200:], flush=True)
                continue
            cv2.imwrite(png, img)
            if idx < 20:
                open(png[:-4] + ".ly", "w").write(ly)
            lab.write(json.dumps(label) + "\n")
            lab.flush()
            ok += 1
    print(f"gen: {ok} pages, {bad} failed (shard {a.shard}); text fonts: "
          + (pinned_fonts() or "the host's"))


def cmd_maps(a):
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from .detector import DEFAULT_MODEL, load_model
    # --det v5 (default): the labels-v5 detector N with its own 32 classes.
    # --det lm: the L+M ensemble (17 classes) as for the prototype: variant
    # 0 of every page is read by the ensemble; with --mix the further
    # variants are read by ONE member (L or M by page parity): cheaper, and
    # slightly noisier maps than the reader will get from the ensemble
    if a.device.startswith("cuda") and a.vram:
        torch.cuda.set_per_process_memory_fraction(a.vram)
    if a.det == "v5":
        models = [load_model(a.model or V5_MODEL, fine=True).to(a.device)]
        paths = []
    else:
        paths = (a.model or DEFAULT_MODEL).split(",")
        models = [load_model(",".join(paths)).to(a.device)]
    if a.mix and len(paths) > 1:
        models += [load_model(p).to(a.device) for p in paths]
    pick = lambda idx, vi: 0 if vi == 0 or len(models) == 1 \
        else 1 + idx % (len(models) - 1)
    slot = GpuSlot(a.gpu_slots, a.out) if a.device.startswith("cuda") \
        and a.gpu_slots else None
    k, n = (int(x) for x in a.shard.split("/"))
    labels = {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("labels-") and f.endswith(".jsonl"):
            for line in open(os.path.join(a.out, f)):
                r = json.loads(line)
                labels[r["page"]] = r
    sdir = os.path.join(a.out, "strips")
    os.makedirs(sdir, exist_ok=True)
    log = open(os.path.join(a.out, f"maps-{k}of{n}.jsonl"), "a")
    done = miss = 0
    for idx in sorted(labels):
        if idx % n != k or idx >= a.max_page or idx < a.min_page:
            continue
        png = os.path.join(a.out, "pages", f"p{idx:05d}.png")
        gray = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        rng = random.Random(zlib.crc32(f"maps/{a.seed}/{idx}".encode()))
        vs = rng.choices(VARIANTS, VAR_W, k=a.variants)
        for vi, var in enumerate(vs):
            out = os.path.join(sdir, f"p{idx:05d}-{vi}.npz")
            vrng = random.Random(zlib.crc32(f"{a.seed}/{idx}/{vi}".encode()))
            if os.path.exists(out):
                continue
            g = degrade_page(gray, var, vrng)
            for attempt in range(6):
                try:
                    sp, _cls, sts = page_strips(models[pick(idx, vi)], g,
                                               a.device, a.amp, a.tiles,
                                               slot)
                    break
                except torch.OutOfMemoryError:
                    import time
                    torch.cuda.empty_cache()
                    time.sleep(3 + 2 * attempt)
            else:
                raise SystemExit("out of GPU memory, giving up")
            want = len(labels[idx]["staves"])
            if len(sts) != want:
                miss += 1
                log.write(json.dumps({"page": idx, "v": vi, "var": var,
                                      "found": len(sts), "want": want,
                                      "sp": sp}) + "\n")
                log.flush()
                continue
            arrs = {}
            for j, (_s, m, gs) in enumerate(sts):
                arrs[f"m{j}"] = m
                arrs[f"g{j}"] = gs
            np.savez_compressed(out, **arrs)
            log.write(json.dumps({"page": idx, "v": vi, "var": var,
                                  "found": want, "want": want,
                                  "det": "N" if a.det == "v5"
                                  else "ELM"[pick(idx, vi)],
                                  "sp": round(sp, 2)}) + "\n")
            log.flush()
            done += 1
    print(f"maps: {done} page variants, {miss} with a wrong staff count "
          f"(shard {a.shard})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "maps", "stat"])
    ap.add_argument("--pages", type=int, default=2500)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--staves", type=int, default=8)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only-val", action="store_true",
                    help="gen: only the validation pages (index % 20 == 0)")
    ap.add_argument("--breve", type=float, default=0.0,
                    help="gen: share of staves in 4/2 with breves")
    ap.add_argument("--wide", type=float, default=0.0,
                    help="gen: share of staves with vocal-score spacing")
    ap.add_argument("--old19", type=float, default=0.0,
                    help="gen: share of one-voice staves with 19th-c. rhythm "
                    "notation (stem tremolo, old quarter rest, straight flags)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default=None)
    ap.add_argument("--det", default="v5", choices=["v5", "lm"],
                    help="detector for the maps: v5 (32 classes) or L+M")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 on cuda")
    ap.add_argument("--tiles", type=int, default=6,
                    help="tiles per detector batch")
    ap.add_argument("--mix", action="store_true",
                    help="variants after the first: one ensemble member")
    ap.add_argument("--max-page", type=int, default=10 ** 9)
    ap.add_argument("--min-page", type=int, default=0)
    ap.add_argument("--gpu-slots", type=int, default=0,
                    help="processes that may use the GPU at once (0: all)")
    ap.add_argument("--vram", type=float, default=0.0,
                    help="cap on this process's share of the GPU memory")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "gen":
        cmd_gen(a)
    elif a.cmd == "maps":
        cmd_maps(a)
    else:
        from collections import Counter
        c = Counter()
        for f in sorted(os.listdir(a.out)):
            if f.startswith("maps-"):
                for line in open(os.path.join(a.out, f)):
                    r = json.loads(line)
                    c[(r["var"], r["found"] == r["want"])] += 1
        print(sorted(c.items()))


if __name__ == "__main__":
    main()
