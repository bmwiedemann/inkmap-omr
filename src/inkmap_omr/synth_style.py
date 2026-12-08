#!/usr/bin/env python3
"""E11b: historical-engraving variants of synthetic pages.

The 19th-century prints (BGA, Sibley, Rösler) have thick staff lines (3-5 px
at a 14-22 px staff space), heavy beams set close together (two beams merge
into one ink run), thick stems, long thick tie/slur arcs and large heads.
LilyPond's default engraving has none of that, and the detector's beam
counting fails exactly there.  This script re-renders existing pages with
random engraving parameters (layout grob properties only, so pass-1 colors
and pass-2 masks still apply unchanged):

  StaffSymbol.thickness 1.0-2.6   Beam.beam-thickness 0.48-0.70
  Beam.length-fraction 0.80-1.0   Stem.thickness 1.3-2.0
  Slur/Tie.thickness 1.2-2.6      NoteHead/Accidental font-size 0-0.6

Output: clean/<dir>-hist/<base>-h.png and .ly beside the originals (same
movement number, so the movement split keeps them on the same side); then
run synth_color.py (new pages only) and synth_color.py --mask2.

Usage: synth_style.py [--synth DIR] [--pages N] [--seed S] [--shard K/N]
"""
import argparse
import glob
import os
import random
import sys
import tempfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
from synth_corpus import render  # noqa: E402

GEMEINFREI = os.path.normpath(os.path.join(HERE, ".."))
WORK = os.path.normpath(os.path.join(GEMEINFREI, "..", "..", "..", "work"))


def style_block(rng):
    u = rng.uniform
    fs = round(u(0.0, 0.6), 2)
    props = [
        ("StaffSymbol.thickness", round(u(1.0, 2.6), 2)),
        ("Beam.beam-thickness", round(u(0.48, 0.70), 3)),
        ("Beam.length-fraction", round(u(0.80, 1.0), 3)),
        ("Stem.thickness", round(u(1.3, 2.0), 2)),
        ("Slur.thickness", round(u(1.2, 2.6), 2)),
        ("Tie.thickness", round(u(1.2, 2.6), 2)),
        ("NoteHead.font-size", fs),
        ("Accidental.font-size", round(fs * u(0.5, 1.0), 2)),
    ]
    return "\n".join(f"      \\override {g} = #{v}" for g, v in props), \
        dict(props)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=os.path.join(WORK, "synth"))
    ap.add_argument("--pages", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    lys = sorted(f for f in glob.glob(os.path.join(a.synth, "clean", "*",
                                                   "*.ly"))
                 if not os.path.basename(os.path.dirname(f))
                 .endswith("-hist"))
    rng = random.Random(a.seed)
    pick = rng.sample(lys, min(a.pages, len(lys)))
    sk, sn = (int(x) for x in a.shard.split("/"))
    jobs = list(enumerate(pick))[sk::sn]
    n_ok = n_err = 0
    with tempfile.TemporaryDirectory() as td:
        for i, ly in jobs:
            src = open(ly).read()
            anchor = "\\context { \\Score"
            if anchor not in src:
                n_err += 1
                continue
            block, _props = style_block(random.Random(a.seed * 100003 + i))
            j = src.index(anchor) + len(anchor)
            out_ly = src[:j] + "\n" + block + "\n" + src[j:]
            d = os.path.dirname(ly)
            od = d + "-hist"
            base = os.path.basename(ly)[:-3] + "-h"
            if os.path.exists(os.path.join(od, base + ".png")):
                continue
            img, info = render(out_ly, td, i, a.dpi)
            for f in os.listdir(td):
                if f.startswith(f"p{i}"):
                    os.remove(os.path.join(td, f))
            if img is None:
                n_err += 1
                continue
            os.makedirs(od, exist_ok=True)
            cv2.imwrite(os.path.join(od, base + ".png"),
                        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            with open(os.path.join(od, base + ".ly"), "w") as f:
                f.write(out_ly)
            n_ok += 1
    print(f"style: {n_ok} pages, {n_err} errors")


if __name__ == "__main__":
    main()
