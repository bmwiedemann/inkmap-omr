#!/usr/bin/env python3
"""E11a substrate: pixel-level symbol boxes for the synthetic corpus.

Re-renders every archived `.ly` (written by synth_corpus.py beside its clean
PNG) with per-grob colors — NoteHead red, Stem dark-red, Beam brick,
Accidental blue, Rest green, dots magenta, scripts (staccato/fermata/
articulations) orange, BreatheMark cyan, dynamics dark blue, structure
(clef/time/barline) dark gray, lyrics/title stay black — and segments the
render into per-class connected components.  The result is
work/synth/boxes/<id>.jsonl-like index plus per-page box lists:

    {"id": ..., "png": <clean png>, "color_png": ...,
     "size": [h, w], "boxes": [[class, x, y, w, h], ...]}

class ids: 0 notehead, 1 stem, 2 beam, 3 accidental, 4 rest, 5 dot,
6 script, 7 breathe, 8 dynamic, 9 structure, 10 text(ink catch-all)
(x, y = top-left, w, h in clean-render pixels)

Colors do not change layout, so the boxes align exactly with the archived
clean render (and with any transform applied to BOTH copies).

Usage: synth_color.py [--synth DIR] [--out DIR] [--limit N]

Further passes over the same pages (colours only, layout unchanged; each
pass is checked against the colour render and not written when the layout
differs, e.g. LilyPond run on a machine with other text fonts):
  --mask2   ties, flags, hollow heads          -> <color>.m2.png (labels v4)
  --mask3   symbol kinds as 12 hues (accidental and clef kinds, octave 8,
            time signature, bar line kinds, ledger lines)
                                               -> <color>.m3.png (labels v5)
  --cls5    v5 class maps <color>.cls5.png and boxes5.K-N.jsonl (classes:
            detector_train.PIX_CLASSES_V5)
  --ly-out DIR / --pdf-in DIR   run LilyPond elsewhere:
      synth_color.py --mask3 --ly-out D; (cd D; ls *.ly | music-farm map
      --creates '{stem}.pdf' -- lilypond {}); synth_color.py --mask3 --pdf-in D
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEMEINFREI = os.path.normpath(os.path.join(HERE, ".."))
WORK = os.path.normpath(os.path.join(GEMEINFREI, "..", "..", "..", "work"))

OVERRIDES = [
    ("NoteHead", "1 0 0"),
    ("Stem", "0.6 0 0"),
    ("Beam", "0.85 0.25 0.25"),
    ("Flag", "0.85 0.25 0.25"),
    ("Accidental", "0 0 1"),
    ("Rest", "0 0.65 0"),
    ("MultiMeasureRest", "0 0.65 0"),
    ("DurationDot", "1 0 1"),
    ("Script", "1 0.55 0"),
    ("BreatheMark", "0.15 0.85 0.85"),
    ("DynamicText", "0 0 0.55"),
    ("BarLine", "0.25 0.25 0.25"),
    ("Clef", "0.25 0.25 0.25"),
    ("TimeSignature", "0.25 0.25 0.25"),
]
COLORS = {i: tuple(int(round(255 * c)) for c in rgb.split())
          != None for i, _g, rgb in [] } if False else None

CLASS_OF = {}
for _i, (_g, _rgb) in enumerate([]):
    pass
# class ids are assigned explicitly to keep the mapping stable
CLASSES = ["notehead", "stem", "beam", "accidental", "rest", "dot",
           "script", "breathe", "dynamic", "structure", "text", "staff",
           "slur"]
COLOR_RGBA = {
    0: (255, 0, 0), 1: (0, 0, 153), 2: (64, 64, 217),     # BGR notehead/stem/beam
    3: (255, 0, 0), 4: (0, 166, 0), 5: (255, 0, 255),     # accidental/rest/dot
    6: (0, 140, 255), 7: (217, 217, 38), 8: (140, 0, 0),  # script/breathe/dynamic
    9: (64, 64, 64), 10: (0, 0, 0),                       # structure/text
}
# accidental shares red with notehead in BGR notation above — fix to blue
COLOR_RGBA[3] = (255, 0, 0)      # placeholder overwritten below
COLOR_RGBA = {
    0: (0, 0, 255),        # notehead     red
    1: (0, 0, 153),        # stem         dark red
    2: (64, 64, 217),      # beam/flag    brick
    3: (255, 0, 0),        # accidental   blue  (BGR!)
    4: (0, 166, 0),        # rest         green
    5: (255, 0, 255),      # dot          magenta
    6: (0, 140, 255),      # script       orange
    7: (217, 217, 38),     # breathe      cyan
    8: (140, 0, 0),        # dynamic      dark blue
    9: (64, 64, 64),       # structure    dark gray
    10: (0, 0, 0),         # text/other   black
    11: (140, 140, 140),   # staff lines  mid gray
    12: (0, 204, 153),     # slur/tie     yellow-green (BGR)
}
TOL = 40                     # per-channel tolerance for antialiasing
MASK_AGREE = 0.97            # mask pass vs colour render: shared ink share


def colorize(ly):
    """Inject the color overrides into the Voice block of an archived .ly."""
    block = "\n".join(
        f'      \\override {g}.color = #(rgb-color {rgb})'
        for g, rgb in [(g, r) for g, r in (
            ("NoteHead", "1 0 0"), ("Stem", "0.6 0 0"),
            ("Beam", "0.85 0.25 0.25"), ("Flag", "0.85 0.25 0.25"),
            ("Accidental", "0 0 1"), ("Rest", "0 0.65 0"),
            ("MultiMeasureRest", "0 0.65 0"), ("Dots", "1 0 1"),
            ("Script", "1 0.55 0"), ("BreathingSign", "0.15 0.85 0.85"),
            ("DynamicText", "0 0 0.55"), ("DynamicLineSpanner",
                                          "0 0 0.55"),
            ("BarLine", "0.25 0.25 0.25"), ("Clef", "0.25 0.25 0.25"),
            ("TimeSignature", "0.25 0.25 0.25"),
            ("StaffSymbol", "0.55 0.55 0.55"),
            ("TrillPitchGroup", "0.25 0.25 0.25"),
            # key signatures are structure, not accidentals and not text:
            # left black they taught the net that a sharp is 'text' at the
            # line start and 'accidental' mid-bar (accidental IoU ~0.15)
            ("KeySignature", "0.25 0.25 0.25"),
            ("KeyCancellation", "0.25 0.25 0.25"),
            ("SpanBar", "0.25 0.25 0.25"),
            ("SystemStartBrace", "0.25 0.25 0.25"),
            ("SystemStartBracket", "0.25 0.25 0.25"),
            ("LedgerLineSpanner", "0.55 0.55 0.55"),
            ("Slur", "0.6 0.8 0"), ("PhrasingSlur", "0.6 0.8 0"),
            ("Tie", "0.6 0.8 0"))])
    LyricText = '      \\override LyricText.color = #(rgb-color 0 0 0)'
    # Score-level defaults reach EVERY voice and staff (two voices on one
    # staff, grand staves, temporary << \\ >> voices); the old injection
    # after the first \\clef only colored that one Voice.
    anchor = "\\context { \\Score"
    if anchor in ly:
        i = ly.index(anchor) + len(anchor)
        return ly[:i] + "\n" + block + "\n" + LyricText + "\n" + ly[i:]
    m = re.search(r"(\\clef [^\n]*\n)", ly)
    if not m:
        return None
    return ly[:m.end()] + block + "\n" + LyricText + "\n" + ly[m.end():]


def colorize_mask2(ly):
    """Second pass for the rhythm/tie classes: everything keeps its default
    black except ties (pure red), flags (pure green) and hollow noteheads
    (duration-log < 2: half and whole notes, pure blue).  Pure primaries
    against black/grey ink survive antialiasing as a hue, so the masks are
    exact without crowding the pass-1 palette; layout is unchanged, so the
    crop box equals pass 1's."""
    block = "\n".join([
        "      \\override Tie.color = #(rgb-color 1 0 0)",
        "      \\override Flag.color = #(rgb-color 0 1 0)",
        "      \\override NoteHead.color = #(lambda (grob) (if (< "
        "(ly:grob-property grob 'duration-log 2) 2) (rgb-color 0 0 1) "
        "(rgb-color 0 0 0)))"])
    anchor = "\\context { \\Score"
    if anchor in ly:
        i = ly.index(anchor) + len(anchor)
        return ly[:i] + "\n" + block + "\n" + ly[i:]
    m = re.search(r"(\\clef [^\n]*\n)", ly)
    if not m:
        return None
    return ly[:m.end()] + block + "\n" + ly[m.end():]


def mask2_planes(img):
    """BGR pass-2 render -> uint8 mask: 1 tie, 2 flag, 3 hollow head."""
    b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
    out = np.zeros(img.shape[:2], np.uint8)
    out[(r - g > 60) & (r - b > 60)] = 1
    out[(g - r > 60) & (g - b > 60)] = 2
    out[(b - r > 60) & (b - g > 60)] = 3
    return out


# ---- pass 3 (labels v5): symbol KINDS as hues --------------------------
# Everything stays black except the grobs below, each in one of 12 fully
# saturated hues 30 degrees apart.  Antialiasing blends a colour with white
# paper or black ink, which changes saturation/value but not the hue, so a
# pixel's kind is its hue bin; the class map (detector_train.class_map5)
# takes the majority kind of every pass-1 component, so faint edge pixels
# do not matter.  Layout is unchanged (colours only).
M3_KINDS = ["none", "sharp", "flat", "natural", "clef_g", "clef_f", "clef_c",
            "clef_8", "timesig", "barline", "barline_double",
            "barline_repeat", "ledger"]
_M3_RGB = {1: "1 0 0", 2: "1 0.5 0", 3: "1 1 0", 4: "0.5 1 0", 5: "0 1 0",
           6: "0 1 0.5", 7: "0 1 1", 8: "0 0.5 1", 9: "0 0 1",
           10: "0.5 0 1", 11: "1 0 1", 12: "1 0 0.5"}


def colorize_mask3(ly):
    """Third pass: accidental kind (Accidental, KeySignature,
    KeyCancellation: sharp / flat / natural; a double flat counts as flat,
    a double sharp stays uncoloured = generic accidental), clef kind (G / F
    / C glyph), the octave 8 of a clef, time signature, bar line kind
    (single / double or final / repeat, SpanBar included) and ledger
    lines."""
    c = {k: f"(rgb-color {v})" for k, v in _M3_RGB.items()}
    blk = "(rgb-color 0 0 0)"
    block = "\n".join([
        "      \\override Accidental.color = #(lambda (grob) (let ((a "
        "(ly:grob-property grob 'alteration 0))) (cond ((= a 1/2) "
        f"{c[1]}) ((< a 0) {c[2]}) ((= a 0) {c[3]}) (else {blk}))))",
        "      \\override KeySignature.color = #(lambda (grob) (let ((al "
        "(ly:grob-property grob 'alteration-alist '()))) (if (and (pair? "
        f"al) (< (cdar al) 0)) {c[2]} {c[1]})))",
        f"      \\override KeyCancellation.color = #{c[3]}",
        "      \\override Clef.color = #(lambda (grob) (let ((g "
        "(ly:grob-property grob 'glyph \"\"))) (cond ((not (string? g)) "
        f"{blk}) ((string-prefix? \"clefs.G\" g) {c[4]}) ((string-prefix? "
        f"\"clefs.F\" g) {c[5]}) ((string-prefix? \"clefs.C\" g) {c[6]}) "
        f"(else {blk}))))",
        f"      \\override ClefModifier.color = #{c[7]}",
        f"      \\override TimeSignature.color = #{c[8]}",
        f"      \\override LedgerLineSpanner.color = #{c[12]}",
    ] + [
        f"      \\override {g}.color = #(lambda (grob) (let ((g "
        "(ly:grob-property grob 'glyph-name \"|\"))) (cond ((not (string? "
        f"g)) {c[9]}) ((string-index g #\\:) {c[11]}) ((> (string-length g) "
        f"1) {c[10]}) (else {c[9]}))))"
        for g in ("BarLine", "SpanBar")])
    anchor = "\\context { \\Score"
    if anchor in ly:
        i = ly.index(anchor) + len(anchor)
        return ly[:i] + "\n" + block + "\n" + ly[i:]
    m = re.search(r"(\\clef [^\n]*\n)", ly)
    if not m:
        return None
    return ly[:m.end()] + block + "\n" + ly[m.end():]


def mask3_planes(img):
    """BGR pass-3 render -> uint8 kind map (index into M3_KINDS, 0 = no
    colour): hue bin of every pixel with a clear colour."""
    i16 = img.astype(np.int16)
    sat = i16.max(2) - i16.min(2)
    hue = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16) * 2
    kind = ((hue + 15) // 30) % 12 + 1
    return np.where(sat >= 70, kind, 0).astype(np.uint8)


def segment(img):
    """BGR image -> per-class box lists via nearest-palette assignment."""
    pal = np.zeros((len(COLOR_RGBA) + 1, 3), np.int32)
    for cid, bgr in COLOR_RGBA.items():
        pal[cid] = bgr
    pal[len(COLOR_RGBA)] = (255, 255, 255)          # paper
    flat = img.reshape(-1, 3).astype(np.int32)
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
    idx = d.argmin(1).reshape(img.shape[:2])
    boxes = []
    for cid in range(len(COLOR_RGBA)):
        mask = (idx == cid).astype(np.uint8)
        if cid != 10:                                # no speck filter for text? specks ok
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    np.ones((3, 3), np.uint8))
        n, _lab, stats, _cen = cv2.connectedComponentsWithStats(mask, 8)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < 6 and cid != 10:
                continue
            if cid in (0, 3, 5, 6, 7, 8) and area > 4000:
                continue                             # a glyph is never huge
            boxes.append([cid, int(x), int(y), int(w), int(h), int(area)])
    return boxes


def flat_id(a, ly):
    """'clean/21-S/m21-S-b001.ly' -> 'clean__21-S__m21-S-b001' (file name of
    a page in --ly-out / --pdf-in directories)."""
    rel = os.path.relpath(os.path.dirname(ly), a.synth)
    return rel.replace(os.sep, "__") + "__" + os.path.basename(ly)[:-3]


def render_mask(a, lys, suffix, colorize_fn, planes_fn):
    """A mask pass (2: .m2.png, 3: .m3.png) for every .ly whose color
    render exists and has no mask file yet.

    --ly-out DIR  only writes the colourized .ly files (one flat directory)
                  so LilyPond can run elsewhere (music-farm);
    --pdf-in DIR  takes DIR/<flat id>.pdf instead of running LilyPond."""
    sk, sn = (int(x) for x in a.shard.split("/"))
    todo = []
    for ly in lys:
        rel = os.path.relpath(os.path.dirname(ly), a.synth)
        base = os.path.basename(ly)[:-3]
        cpng = os.path.join(a.out, rel, base + ".png")
        if os.path.exists(cpng) and not os.path.exists(cpng[:-4] + suffix):
            todo.append((ly, cpng))
    if a.limit:
        todo = todo[:a.limit]
    todo = todo[sk::sn]
    n_ok = n_err = n_bad = 0
    if a.ly_out:
        os.makedirs(a.ly_out, exist_ok=True)
        for ly, _cpng in todo:
            cly = colorize_fn(open(ly).read())
            if cly is None:
                n_err += 1
                continue
            with open(os.path.join(a.ly_out, flat_id(a, ly) + ".ly"),
                      "w") as f:
                f.write(re.sub(r"paper-height = \d+\\cm",
                               lambda _m: "paper-height = 40\\cm", cly))
            n_ok += 1
        print(f"{n_ok} .ly files -> {a.ly_out} ({n_err} errors)")
        return
    with tempfile.TemporaryDirectory() as td:
        for i, (ly, cpng) in enumerate(todo):
            path = os.path.join(td, f"m{i}")
            if a.pdf_in:
                src = os.path.join(a.pdf_in, flat_id(a, ly) + ".pdf")
                if not os.path.exists(src):
                    n_err += 1
                    continue
                import shutil
                shutil.copyfile(src, path + ".pdf")
            else:
                cly = colorize_fn(open(ly).read())
                if cly is None:
                    n_err += 1
                    continue
                with open(path + ".ly", "w") as f:
                    f.write(re.sub(r"paper-height = \d+\\cm",
                                   lambda _m: "paper-height = 40\\cm",
                                   cly))
                r = subprocess.run(["lilypond", "-dno-point-and-click", "-o",
                                    path, path + ".ly"],
                                   capture_output=True, text=True)
                if r.returncode != 0 or not os.path.exists(path + ".pdf"):
                    n_err += 1
                    continue
            subprocess.run(["pdftoppm", "-png", "-r", str(a.dpi),
                            path + ".pdf", path], check=True,
                           capture_output=True)
            pngs = sorted((p for p in os.listdir(td)
                           if p.startswith(f"m{i}-") and p.endswith(".png")),
                          key=lambda s_: int(re.search(r"-(\d+)\.png$",
                                                       s_).group(1)))
            imgs = [cv2.imread(os.path.join(td, p)) for p in pngs]
            img = imgs[0] if len(imgs) == 1 else np.vstack(imgs)
            for p in pngs:
                os.remove(os.path.join(td, p))
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ys, xs = np.where(g < 250)        # same crop rule as pass 1
            if len(ys):
                img = img[max(0, ys.min() - 20):ys.max() + 20,
                          max(0, xs.min() - 20):xs.max() + 20]
            refc = cv2.imread(cpng)
            if refc is None:
                n_err += 1
                continue
            ref = cv2.cvtColor(refc, cv2.COLOR_BGR2GRAY)
            planes = planes_fn(img)
            ink = (img.min(2) < 160).astype(np.uint8)
            if ref.shape != img.shape[:2]:
                # a faint antialiased extreme pixel can move the ink crop by
                # 1-2 px between the passes: re-register by ink overlap
                dh = ref.shape[0] - img.shape[0]
                dw = ref.shape[1] - img.shape[1]
                if abs(dh) > 3 or abs(dw) > 3:
                    n_err += 1
                    continue
                g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
                r1 = ref < 128
                best = None
                for oy in range(-3, 4):
                    for ox in range(-3, 4):
                        A = np.zeros(ref.shape, bool)
                        P_ = np.zeros(ref.shape, np.uint8)
                        I_ = np.zeros(ref.shape, np.uint8)
                        y0, x0 = max(0, oy), max(0, ox)
                        sy, sx = max(0, -oy), max(0, -ox)
                        hh = min(ref.shape[0] - y0, img.shape[0] - sy)
                        ww = min(ref.shape[1] - x0, img.shape[1] - sx)
                        if hh <= 0 or ww <= 0:
                            continue
                        A[y0:y0 + hh, x0:x0 + ww] = g2[sy:sy + hh, sx:sx + ww]
                        P_[y0:y0 + hh, x0:x0 + ww] = planes[sy:sy + hh,
                                                            sx:sx + ww]
                        I_[y0:y0 + hh, x0:x0 + ww] = ink[sy:sy + hh,
                                                         sx:sx + ww]
                        sc = (A & r1).sum()
                        if best is None or sc > best[0]:
                            best = (sc, P_, I_)
                planes, ink = best[1], best[2]
            # the pass must have the layout of the colour render: LilyPond
            # on a machine with other text fonts spaces lyrics and titles
            # differently (seen on one farm server), and the page size alone
            # does not show it.  Ink of each render within 1 px of the other.
            rink = (refc.min(2) < 160).astype(np.uint8)
            k3 = np.ones((3, 3), np.uint8)
            a_in_b = (rink & cv2.dilate(ink, k3)).sum() / max(1, rink.sum())
            b_in_a = (ink & cv2.dilate(rink, k3)).sum() / max(1, ink.sum())
            if min(a_in_b, b_in_a) < MASK_AGREE:
                n_bad += 1
                continue
            tmp = cpng[:-4] + suffix[:-4] + f".tmp{os.getpid()}.png"
            cv2.imwrite(tmp, planes)
            os.replace(tmp, cpng[:-4] + suffix)
            os.remove(path + ".pdf")
            n_ok += 1
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    print(f"mask {suffix}: {n_ok} pages, {n_err} errors, {n_bad} with a "
          f"layout unlike the colour render (not written)")


def render_mask2(a, lys):
    """Pass 2 (ties, flags, hollow heads) -> <color png>.m2.png."""
    return render_mask(a, lys, ".m2.png", colorize_mask2, mask2_planes)


def render_mask3(a, lys):
    """Pass 3 (symbol kinds, labels v5) -> <color png>.m3.png."""
    return render_mask(a, lys, ".m3.png", colorize_mask3, mask3_planes)


def build_cls5(a):
    """Labels v5 for every page of boxes.jsonl that has a pass-3 mask:
    writes the <color>.cls5.png cache and one line per page with the boxes
    of the rare reader classes (clefs, key and time signatures, double and
    repeat bar lines) to boxes5.K-N.jsonl (one file per shard, rewritten)."""
    from . import detector_train as T
    T.set_labels("v5")
    sk, sn = (int(x) for x in a.shard.split("/"))
    recs = [json.loads(l) for l in open(os.path.join(a.out, "boxes.jsonl"))]
    recs.sort(key=lambda r: r["id"])
    recs = recs[sk::sn]
    if a.limit:
        recs = recs[:a.limit]
    out = os.path.join(a.out, f"boxes5.{sk}-{sn}.jsonl")
    n_ok = n_miss = 0
    counts = {}
    with open(out + ".tmp", "w") as f:
        for i, rec in enumerate(recs):
            clean = cv2.imread(rec["png"], cv2.IMREAD_GRAYSCALE)
            cls = T.class_map5(rec, clean.shape) if clean is not None \
                else None
            if cls is None:
                n_miss += 1
                continue
            b5 = T.boxes5_of(cls)
            for b in b5:
                counts[b[0]] = counts.get(b[0], 0) + 1
            f.write(json.dumps({"id": rec["id"], "boxes5": b5}) + "\n")
            n_ok += 1
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(recs)}", flush=True)
    os.replace(out + ".tmp", out)
    print(f"cls5: {n_ok} pages, {n_miss} without mask; boxes "
          + ", ".join(f"{T.PIX_CLASSES_V5[c]} {n}"
                      for c, n in sorted(counts.items())) + f" -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=os.path.join(WORK, "synth"))
    ap.add_argument("--out", default=os.path.join(WORK, "synth", "color"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--redo", action="store_true",
                    help="re-render pages already in boxes.jsonl (default: "
                         "only new .ly files are processed)")
    ap.add_argument("--mask2", action="store_true",
                    help="render ONLY the pass-2 masks (ties, flags, hollow "
                         "heads) for pages already in boxes.jsonl -> "
                         "<color png>.m2.png beside the color render")
    ap.add_argument("--mask3", action="store_true",
                    help="render ONLY the pass-3 kind masks (labels v5: "
                         "accidental/clef/barline kinds, time signature, "
                         "ledger lines) -> <color png>.m3.png")
    ap.add_argument("--cls5", action="store_true",
                    help="build the v5 class maps (<color>.cls5.png) and "
                         "boxes5.K-N.jsonl from the pass-3 masks")
    ap.add_argument("--ly-out", default=None,
                    help="with --mask2/--mask3: only write the colourized "
                         ".ly files into this directory (LilyPond then runs "
                         "elsewhere, e.g. music-farm map lilypond)")
    ap.add_argument("--pdf-in", default=None,
                    help="with --mask2/--mask3: read DIR/<name>.pdf of the "
                         "--ly-out files instead of running LilyPond")
    ap.add_argument("--shard", default="0/1",
                    help="K/N: process every N-th page (parallel runs; all "
                         "shards append to the same boxes.jsonl)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lys = []
    for root, _dirs, files in os.walk(os.path.join(a.synth, "clean")):
        for f in sorted(files):
            if f.endswith(".ly"):
                lys.append(os.path.join(root, f))
    lys.sort()
    idx_path = os.path.join(a.out, "boxes.jsonl")
    if a.mask2:
        return render_mask2(a, lys)
    if a.mask3:
        return render_mask3(a, lys)
    if a.cls5:
        return build_cls5(a)
    if not a.redo and os.path.exists(idx_path):
        done = set()
        for l in open(idx_path):
            try:
                done.add(json.loads(l)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
        lys = [ly for ly in lys
               if f"{os.path.relpath(os.path.dirname(ly), a.synth)}/"
                  f"{os.path.basename(ly)[:-3]}" not in done]
        print(f"{len(done)} pages already boxed, {len(lys)} new")
    if a.limit:
        lys = lys[:a.limit]
    sk, sn = (int(x) for x in a.shard.split("/"))
    lys = lys[sk::sn]
    index = []
    n_err = 0
    with tempfile.TemporaryDirectory() as td:
        for i, ly in enumerate(lys):
            base = os.path.basename(ly)[:-3]
            rel = os.path.relpath(os.path.dirname(ly), a.synth)
            cly = colorize(open(ly).read())
            if cly is None:
                n_err += 1
                continue
            path = os.path.join(td, f"c{i}")
            # single tall page (matches synth_corpus.render)
            import re as _re
            with open(path + ".ly", "w") as f:
                f.write(_re.sub(r"paper-height = \d+\\cm",
                                lambda _m: "paper-height = 40\\cm", cly))
            r = subprocess.run(["lilypond", "-o", path, path + ".ly"],
                               capture_output=True, text=True)
            pdf = path + ".pdf"
            if r.returncode != 0 or not os.path.exists(pdf):
                n_err += 1
                continue
            subprocess.run(["pdftoppm", "-png", "-r", str(a.dpi), pdf, path],
                           check=True, capture_output=True)
            def nat(s):
                m = re.search(r"-(\d+)\.png$", s)
                return int(m.group(1)) if m else 0
            pngs = sorted((p for p in os.listdir(td)
                           if p.startswith(f"c{i}-") and p.endswith(".png")),
                          key=nat)
            imgs = [cv2.imread(os.path.join(td, p)) for p in pngs]
            img = imgs[0] if len(imgs) == 1 else np.vstack(imgs)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ys, xs = np.where(g < 250)
            if len(ys):
                img = img[max(0, ys.min() - 20):ys.max() + 20,
                          max(0, xs.min() - 20):xs.max() + 20]
            boxes = segment(img)
            color_png = os.path.join(a.out, rel, base + ".png")
            os.makedirs(os.path.dirname(color_png), exist_ok=True)
            cv2.imwrite(color_png, img)
            clean_png = os.path.join(a.synth, rel, base + ".png")
            entry = {"id": f"{rel}/{base}", "png": clean_png,
                     "color_png": color_png, "size": list(img.shape[:2]),
                     "boxes": boxes}
            index.append(entry)
            with open(os.path.join(a.out, "boxes.jsonl"), "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(lys)}")
    print(f"boxed {len(index)} pages, {n_err} errors -> {a.out}/boxes.jsonl")


if __name__ == "__main__":
    main()
