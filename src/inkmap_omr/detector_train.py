#!/usr/bin/env python3
"""E11a v0: detection heads for the fourth reader — a compact UNet trained on
the synthetic color corpus (scripts/synth_color.py) for per-pixel symbol
classes, evaluated on the degraded variants for robustness and on the E11a
fixture for the accidental class.

The model: light UNet, in=1 (grayscale), out=K classes
  0 paper, 1 staff, 2 notehead, 3 stem/beam, 4 accidental, 5 rest,
  6 dot, 7 script(fermata/articulation), 8 breathe, 9 dynamic, 10 structure
  (clef/time/barline), 11 text

The pixel classes merge the fine boxes where a detector head never needs the
distinction (stem/beam; the box data keeps them separate).  Training samples
are 256x256 crops of clean renders; validation crops of scan/photo variants
(NOT used for training) measure the degradation robustness; the accidental
head additionally gets scored on the real-scan e11sweep crops (coarse, no
pixel truth there — a qualitative overlay is written).

~0.12 M params at ch=16 (--ch scales it), torch CPU.  Output: work/synth/model/unet_det.pt and a
report with per-class IoU + a few overlay PNGs.

Usage: detector_train.py train [--synth DIR] [--out DIR] [--epochs N]
       detector_train.py eval  [--synth DIR] [--out DIR]

Labels v5 (--labels v5, 32 classes, PIX_CLASSES_V5 below): the reader
classes on top of the 17 of v4.  Labels v6 (33): v5 + noise (id 32), crop
files made by synth_noise.py crops.  --resume continues a run from its per-epoch
checkpoint (OUT/ckpt.pt).
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import subprocess

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
GEMEINFREI = os.path.normpath(os.path.join(HERE, ".."))
WORK = os.path.normpath(os.path.join(GEMEINFREI, "..", "..", "..", "work"))

# palette of synth_color.py (BGR) -> coarse classes
import cv2  # noqa: E402

# v4 (rhythm/tie classes): ids 0-12 keep their meaning (3 is now the stem
# alone), 13-16 are new; 13-class models (labels v3) still load and run
PIX_CLASSES = ["paper", "staff", "notehead", "stem", "accidental", "rest",
               "dot", "script", "breathe", "dynamic", "structure", "text",
               "slur", "beam", "flag", "tie", "notehead_hollow"]
PIX_CLASSES_V3 = PIX_CLASSES[:13]
# v5 (reader classes, 29 Nov): ids 0-16 unchanged, 17-31 appended.  They
# split what a reader has to tell apart: ledger lines (were 'staff'), the
# clef glyph kinds, the octave 8 under a clef (was 'text'), the time
# signature, key-signature accidentals by kind, bar line kinds (all were
# 'structure') and in-measure accidentals by kind (were 'accidental').
# What stays in the old ids: 4 = other accidentals (double sharp), 10 =
# other structure (brace, bracket, trill pitch group).
PIX_CLASSES_V5 = PIX_CLASSES + [
    "ledger", "clef_g", "clef_f", "clef_c", "clef_8", "timesig",
    "key_sharp", "key_flat", "key_natural", "barline", "barline_double",
    "barline_repeat", "acc_sharp", "acc_flat", "acc_natural"]
# v5 id -> v4 id (collapsing a v5 map or v5 probabilities gives the v4 view)
V5_TO_V4 = list(range(17)) + [1, 10, 10, 10, 11, 10, 10, 10, 10, 10, 10, 10,
                              4, 4, 4]
# v6 (2 Dec): v5 + 'noise' (id 32): ink that is not music -- printing and
# copying artifacts (specks, stains, show-through, scanner streaks, shadows,
# smudges; synth_noise.py).  Music under an artifact keeps its own class.
# v6 -> v4 / v5 (detector.load_model): the noise probability is renormalised
# away (or counted as paper), so v4/v5 callers work unchanged.
NOISE = 32
PIX_CLASSES_V6 = PIX_CLASSES_V5 + ["noise"]
V6_TO_V4 = V5_TO_V4 + [0]
V6_TO_V5 = list(range(32)) + [0]
# pass-1 class -> {pass-3 kind (synth_color.M3_KINDS index) -> v5 class}
M3_PROMOTE = {4: {1: 29, 2: 30, 3: 31},
              10: {1: 23, 2: 24, 3: 25, 4: 18, 5: 19, 6: 20, 8: 22, 9: 26,
                   10: 27, 11: 28},
              1: {12: 17}}        # + the octave 8 (kind 7 -> 21), pixel-wise
# v5 classes worth centring crops on (they sit at line starts or are rare)
RARE5 = (18, 19, 20, 21, 22, 23, 24, 25, 27, 28)
LABELS = "v4"            # label version of the maps make_page() returns


def set_labels(version):
    """'v4' (17 classes, default) or 'v5' (32 classes) for everything that
    builds label maps in this process (set before starting worker pools)."""
    global LABELS
    if version not in ("v4", "v5", "v6"):
        raise ValueError(version)
    LABELS = version


def classes():
    """Class names of the active label version."""
    return {"v5": PIX_CLASSES_V5, "v6": PIX_CLASSES_V6}.get(LABELS,
                                                             PIX_CLASSES)
FINE = {0: 2, 1: 3, 2: 13, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10,
        10: 11, 11: 1, 12: 12}
HEAD_CLASSES = (2, 16)        # filled + hollow noteheads
# synth_color fine classes [notehead, stem, beam, accidental, rest, dot,
# script, breathe, dynamic, structure, text, staff] -> coarse pix classes
# [paper, staff, notehead, stemb, accidental, rest, dot, script, breathe,
# dynamic, structure, text]
# the synth_color palette: BGR values used in COLOR_RGBA there
E11_PALETTE = {
    0: (0, 0, 255), 1: (0, 0, 153), 2: (64, 64, 217), 3: (255, 0, 0),
    4: (0, 166, 0), 5: (255, 0, 255), 6: (0, 140, 255), 7: (217, 217, 38),
    8: (140, 0, 0), 9: (64, 64, 64), 10: (0, 0, 0), 11: (140, 140, 140),
    12: (0, 204, 153),
}


PAPER_FINE = len(E11_PALETTE)          # extra palette slot: white paper


def color_to_class(img):
    """BGR color render -> coarse-class index image.  White paper is its own
    palette entry (-> class 0): without it, paper fell to the nearest ink
    color (staff gray), i.e. the whole background was labelled 'staff'.
    Antialiased edge pixels go to whichever of paper/ink is nearer."""
    pal = np.zeros((len(E11_PALETTE) + 1, 3), np.int32)
    for k, v in E11_PALETTE.items():
        pal[k] = v
    pal[PAPER_FINE] = (255, 255, 255)
    flat = img.reshape(-1, 3).astype(np.int32)
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
    fine = d.argmin(1).astype(np.uint8).reshape(img.shape[:2])
    lut = np.zeros(256, np.uint8)
    for f, c in FINE.items():
        lut[f] = c
    lut[PAPER_FINE] = 0
    return lut[fine]


class UNet(nn.Module):
    """Light UNet.  depth = number of resolution levels: 3 (default, the
    original net) reaches ~40 px (~2 staff spaces) — too little context to
    tell a key-signature sharp from an in-bar accidental; depth 5 reaches
    ~190 px (~9 spaces) for a few more parameters."""

    def __init__(self, cin=1, cout=len(PIX_CLASSES), ch=16, depth=3,
                 norm=False):
        super().__init__()

        def blk(ci, co):
            if norm:      # BatchNorm: needed to train depth 5 stably
                return nn.Sequential(
                    nn.Conv2d(ci, co, 3, padding=1, bias=False),
                    nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                    nn.Conv2d(co, co, 3, padding=1, bias=False),
                    nn.BatchNorm2d(co), nn.ReLU(inplace=True))
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1), nn.ReLU(inplace=True))
        widths = [ch * min(2 ** i, 8) for i in range(depth)]
        self.down = nn.ModuleList(
            [blk(cin if i == 0 else widths[i - 1], widths[i])
             for i in range(depth)])
        self.up = nn.ModuleList(
            [blk(widths[i + 1] + widths[i], widths[i])
             for i in range(depth - 1)])
        self.p = nn.MaxPool2d(2)
        self.u = nn.Upsample(scale_factor=2, mode="nearest")
        self.out = nn.Conv2d(ch, cout, 1)
        self.drop = nn.Dropout2d(0.1)
        self.depth = depth

    def forward(self, x):
        # pad H, W to a multiple of 2^(depth-1) (paper = +1 after the input
        # normalisation) so arbitrary page/bar crops pass; crop back after
        m = 2 ** (self.depth - 1)
        H, W = x.shape[-2:]
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = nn.functional.pad(x, (0, pw, 0, ph), value=1.0)
            return self._forward(x)[..., :H, :W]
        return self._forward(x)

    def _forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            if i:
                x = self.p(self.drop(x) if i == 1 else x)
            x = d(x)
            skips.append(x)
        for i in range(self.depth - 2, -1, -1):
            x = self.up[i](torch.cat([self.u(x), skips[i]], dim=1))
        return self.out(x)

    # checkpoints of the original 3-level net used named layers
    _OLD = {"d1": "down.0", "d2": "down.1", "d3": "down.2",
            "b2": "up.1", "b1": "up.0"}

    def load_state_dict(self, sd, strict=True):
        sd = {(self._OLD.get(k.split(".")[0], k.split(".")[0]) + k[
            len(k.split(".")[0]):]): v for k, v in sd.items()}
        return super().load_state_dict(sd, strict)


def load_index(synth):
    path = os.path.join(synth, "color", "boxes.jsonl")
    if not os.path.exists(path):
        sys.exit(f"missing {path} — run synth_color.py first")
    out = []
    for l in open(path):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            continue                      # partial line while the writer runs
    if LABELS in ("v5", "v6"):
        import glob
        b5 = {}
        for f in sorted(glob.glob(os.path.join(synth, "color",
                                               "boxes5*.jsonl"))):
            for l in open(f):
                try:
                    d = json.loads(l)
                except json.JSONDecodeError:
                    continue
                b5[d["id"]] = d["boxes5"]
        for r in out:
            r["boxes5"] = b5.get(r["id"], [])
    return out


SCALE_JITTER = (0.6, 1.4)   # random render-scale jitter range


def apply_1bit(img, rng, dirty=False):
    """1-bit scan look: hard threshold, no antialiasing, paper specks.
    dirty=True adds the copier contrast + grey-noise wash of a bad photocopy
    before thresholding (the '1bitphoto' variant)."""
    o = img.astype(np.float32)
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    if dirty:
        o = o + np.random.default_rng(seed).normal(0, 10, o.shape)
        o = np.clip((o - 128) * 1.7 + 128, 0, 255)
    o = np.where(o < 128, 0, 255).astype(np.uint8)
    nrng = np.random.default_rng(seed)
    speck = nrng.random(o.shape) < 0.0007
    o[speck] = int(rng.uniform(60, 160)) if rng is not None else 128
    salt = nrng.random(o.shape) < (0.0008 if dirty else 0.0003)
    o[salt] = 255
    return o


def apply_worn(img, rng):
    """Worn 1-bit print (Sibley): white holes of 1-4 px inside the ink
    (filled heads come out specked, beams hatched) and hairline stems
    broken into dashes.  Hard threshold first; labels stay unchanged, so
    the net learns that a specked head is still filled and a dashed hairline
    still a stem."""
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    nr = np.random.default_rng(seed)
    o = np.where(img < 128, 0, 255).astype(np.uint8)
    ink = o == 0
    # thin all strokes a little (hairline stems/beams), as worn plates do
    # (horizontal erosion only: thins stems, leaves staff lines and beams)
    if nr.random() < 0.5:
        ink = cv2.dilate(o, np.ones((1, 2), np.uint8)) == 0
    # blobby holes: blurred noise above a threshold, only on ink
    sig = nr.uniform(1.0, 2.2)
    f = cv2.GaussianBlur(nr.random(o.shape).astype(np.float32), (0, 0), sig)
    f = (f - f.mean()) / (f.std() + 1e-6)
    holes = f > nr.uniform(1.0, 1.6)
    ink &= ~holes
    o = np.where(ink, 0, 255).astype(np.uint8)
    speck = nr.random(o.shape) < 0.0002
    o[speck] = 0
    return o


def _smooth_field(nr, h, w, cells):
    """A smooth random field in [0, 1] (bicubic upsampling of a coarse grid)."""
    g = nr.random((cells + 1, cells + 1)).astype(np.float32)
    f = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    f -= f.min()
    return f / max(float(f.max()), 1e-6)


def apply_phone(img, cls, rng, page=None):
    """Phone photo of a printed page (Taize songbook, 30 Nov): what the v5
    detector failed on there is washed-out, grey ink in parts of the page
    (glare, uneven light, HDR tone mapping; filled heads read as hollow,
    beams lost) and blur, so those get the widest ranges; plus a mild page
    curl (cylinder warp, labels warped alike), a highlighter band over a
    voice, sharpening halos, sensor noise and JPEG.  Returns (img, cls).
    page=(page_h, page_w, x0) when img is a window of a page starting at
    column x0: the curl is drawn at page scale and its shift at the
    window centre is removed (no ink slides out of the window)."""
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    nr = np.random.default_rng(seed)
    h, w = img.shape[:2]
    ph, pw, px0 = page if page is not None else (h, w, 0)
    o = img.astype(np.float32)
    # page curl: rows bend by a parabola across the width, columns shift a
    # little towards the bend (the page bulges up from the gutter)
    if nr.random() < 0.7:
        amp = nr.uniform(0.002, 0.012) * ph
        x = np.arange(w, dtype=np.float32)
        c0 = nr.uniform(-0.3, 1.3) * pw
        bend = amp * ((x + px0 - c0) / pw) ** 2 * (1 if nr.random() < 0.5 else -1)
        tilt = nr.uniform(-0.004, 0.004) * (x + px0 - pw / 2)
        if page is not None:
            bend = bend - bend[w // 2]
            tilt = tilt - tilt[w // 2]
        mapy = np.arange(h, dtype=np.float32)[:, None] + (bend + tilt)[None, :]
        mapx = np.repeat(x[None, :], h, 0)
        o = cv2.remap(o, mapx, mapy, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        cls = cv2.remap(cls, mapx, mapy, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # highlighter band along a random horizontal stretch (pink reads as a
    # light grey band in the grey image), only on some pages
    if nr.random() < 0.2:
        y = int(nr.uniform(0.1, 0.9) * h)
        bh = int(nr.uniform(6, 16))
        x0 = int(nr.uniform(0, 0.6) * w)
        x1 = min(w, x0 + int(nr.uniform(0.2, 0.6) * w))
        o[max(0, y - bh):y + bh, x0:x1] *= nr.uniform(0.82, 0.95)
    # blur (focus, hand shake): isotropic or a short motion streak
    if nr.random() < 0.8:
        if nr.random() < 0.7:
            o = cv2.GaussianBlur(o, (0, 0), nr.uniform(0.4, 2.0))
        else:
            n = int(nr.integers(3, 8))
            k = np.zeros((n, n), np.float32)
            k[n // 2, :] = 1.0 / n
            M = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5),
                                        nr.uniform(0, 180), 1.0)
            k = cv2.warpAffine(k, M, (n, n))
            o = cv2.filter2D(o, -1, k / max(float(k.sum()), 1e-6))
    # contrast field: ink lifted towards the paper where the light is
    # flat or glaring (c = 1 keeps black ink, c = 0.3 makes it light grey)
    cmin = nr.uniform(0.25, 0.85)
    c = cmin + (1 - cmin) * _smooth_field(nr, h, w, int(nr.integers(1, 5)))
    if nr.random() < 0.4:                      # a glare blob
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = nr.uniform(0, h), nr.uniform(0, w)
        r = nr.uniform(0.1, 0.4) * max(h, w)
        c = c * (1 - nr.uniform(0.3, 0.7) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    paper = nr.uniform(170, 250)
    o = paper - (paper - o * paper / 255) * c
    # illumination: a slow multiplicative ramp
    o = o * (0.75 + 0.3 * _smooth_field(nr, h, w, 2))
    # sharpening halos (phone HDR / unsharp mask)
    if nr.random() < 0.5:
        bl = cv2.GaussianBlur(o, (0, 0), nr.uniform(1.0, 3.0))
        o = o + nr.uniform(0.3, 1.5) * (o - bl)
    o = o + nr.normal(0, nr.uniform(1.5, 7.0), o.shape)
    o = np.clip(o, 0, 255).astype(np.uint8)
    q = int(nr.integers(40, 90))
    ok, enc = cv2.imencode(".jpg", o, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        o = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return o, cls


def _stem_strokes(img, cls, nr, share):
    """Stem tremolo strokes (repeated-note abbreviations, common in string
    parts of early-19th-c. full scores): 1-3 thick slanted bars across the
    middle of a stem, labelled 'script' (7) — no reader class says
    'tremolo', and as script they no longer pass for heads, flags or beams
    (Mozart Requiem, 30 Nov: 10 of 16 sampled missed_note flags)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 3).astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if h < 25 or w > 6 or nr.random() > share:
            continue
        sp = h / 3.5                                   # a stem is ~3.5 spaces
        cx = x + w / 2.0
        cy = y + h * nr.uniform(0.35, 0.65)
        half = sp * nr.uniform(0.5, 0.8)
        th = sp * nr.uniform(0.3, 0.5)
        slope = nr.uniform(0.3, 0.6)
        k = int(nr.integers(1, 4))
        for j in range(k):
            yc = cy + (j - (k - 1) / 2) * sp * 0.75
            pts = np.array([[cx - half, yc + slope * half],
                            [cx + half, yc - slope * half],
                            [cx + half, yc - slope * half + th],
                            [cx - half, yc + slope * half + th]], np.int32)
            cv2.fillPoly(img, [pts], 0)
            cv2.fillPoly(cls, [pts], 7)
    return img, cls


def _req_heads(img, cls, nr):
    """Replace each hollow head (class 16) by the Requiem's shape (measured on
    125 heads of IMSLP26746, 1 Dec): width 1.8-2.0 staff spaces, height
    0.78-0.87, axis horizontal, outline 3-5 px at the sides and bottom and
    often heavier on top, the hole a horizontal slit (0.30-0.39 sp high).
    The old head's ink is erased (staff lines through it are restored), the
    new ring is drawn anchored at the stem side and labelled 16."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 16).astype(np.uint8), 8)
    H, W = cls.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < 5 or h < 4 or a < 12:
            continue
        sp = h / 1.05                          # an engraved hollow head is ~1.05 sp tall
        nw = sp * nr.uniform(1.75, 2.05)
        nh = sp * nr.uniform(0.76, 0.9)
        side = max(2.0, sp * nr.uniform(0.2, 0.3))
        slit = sp * nr.uniform(0.26, 0.38)          # hole height
        tb = max(2.5, nh - slit)                   # top + bottom outline
        share_top = nr.uniform(0.45, 0.7)          # the top is often heavier
        top, bot = tb * share_top, tb * (1 - share_top)
        # anchor: keep the edge where a stem touches the head
        stem = (cls == 3)
        yy0, yy1 = max(0, y - 2), min(H, y + h + 2)
        lt = stem[yy0:yy1, max(0, x - 2):x + 2].any()
        rt = stem[yy0:yy1, x + w - 2:min(W, x + w + 2)].any()
        cy = y + h / 2.0
        if rt and not lt:
            cx = x + w - nw / 2.0
        elif lt and not rt:
            cx = x + nw / 2.0
        else:
            cx = x + w / 2.0
        # erase the old head; restore staff/ledger rows that ran through it
        m = (lab == i)
        img[m] = 255
        cls[m] = 0
        for row in range(y, y + h):
            l = cls[row, max(0, x - 3):x]
            r = cls[row, x + w:min(W, x + w + 3)]
            for k in (1, 17):
                if (l == k).any() and (r == k).any():
                    seg = m[row]
                    img[row, seg] = 0
                    cls[row, seg] = k
        # draw the new ring: outer ellipse minus an inner slit
        ax, ay = nw / 2.0, nh / 2.0
        yg, xg = np.mgrid[0:H, 0:W]
        xs, ys = xg - cx, yg - cy
        outer = (xs / ax) ** 2 + (ys / ay) ** 2 <= 1.0
        ix = max(0.5, ax - side)
        iy_t, iy_b = max(0.6, ay - top), max(0.6, ay - bot)
        iy = np.where(ys < 0, iy_t, iy_b)
        inner = (xs / ix) ** 2 + (ys / iy) ** 2 <= 1.0
        ring = outer & ~inner
        img[ring] = 0
        cls[ring] = 16
        # what was inside the slit is paper (a staff line through it stays)
        hole = inner & outer & (cls != 1) & (cls != 17)
        img[hole] = 255
        cls[hole] = 0
    return img, cls


def _req_strokes(img, cls, nr, share):
    """Tremolo strokes as on the Requiem's half notes: 1-2 thick slanted bars
    on the stem's far half (0.45-0.85 of its length from the head), ~1 sp
    long, 0.22-0.38 sp thick, rising to the right; labelled 'script' (7)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 3).astype(np.uint8), 8)
    H, W = cls.shape
    heads = (cls == 2) | (cls == 16)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if h < 25 or w > 6 or nr.random() > share:
            continue
        sp = h / 3.5
        top_head = heads[max(0, y - 3):y + 4, max(0, x - 8):x + w + 8].any()
        bot_head = heads[max(0, y + h - 4):min(H, y + h + 3), max(0, x - 8):x + w + 8].any()
        f = nr.uniform(0.45, 0.85)
        if bot_head and not top_head:
            f = 1.0 - f                            # head at the bottom: strokes near the top
        cx = x + w / 2.0
        cy = y + h * f
        half = sp * nr.uniform(0.45, 0.65)
        th = sp * nr.uniform(0.22, 0.38)
        slope = nr.uniform(0.35, 0.6)
        k = 1 if nr.random() < 0.6 else 2
        for j in range(k):
            yc = cy + (j - (k - 1) / 2) * sp * 0.6
            pts = np.array([[cx - half, yc + slope * half],
                            [cx + half, yc - slope * half],
                            [cx + half, yc - slope * half + th],
                            [cx - half, yc + slope * half + th]], np.int32)
            cv2.fillPoly(img, [pts], 0)
            cv2.fillPoly(cls, [pts], 7)
    return img, cls


def apply_reqprint(img, cls, rng):
    """'reqprint' (1 Dec): the Requiem's hollow heads and tremolo strokes
    (_req_heads, _req_strokes), then the oldprint ink spread and 1-bit.
    Returns (img, cls)."""
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    nr = np.random.default_rng(seed)
    img = img.copy()
    cls = cls.copy()
    img, cls = _req_heads(img, cls, nr)
    if nr.random() < 0.7:
        # staff and ledger lines 1.5-2x as thick (4 px at a 23 px space)
        k = int(nr.integers(2, 4))
        ln = ((cls == 1) | (cls == 17)).astype(np.uint8)
        grown = cv2.dilate(ln, np.ones((k, 1), np.uint8)) > 0
        add = grown & (cls == 0)
        img[add] = 0
        src = cv2.dilate(np.where(cls == 17, 2, ln).astype(np.uint8), np.ones((k, 1), np.uint8))
        cls[add] = np.where(src[add] == 2, 17, 1)
    if nr.random() < 0.8:
        img, cls = _req_strokes(img, cls, nr, nr.uniform(0.3, 0.8))
    if nr.random() < 0.35:
        img, cls = thicken_pair(img, cls, rng)
    o = img.astype(np.float32)
    o = cv2.GaussianBlur(o, (0, 0), nr.uniform(0.4, 1.0))
    t = nr.uniform(110, 175)
    o = np.where(o < t, 0, 255).astype(np.uint8)
    speck = nr.random(o.shape) < 0.0005
    o[speck] = 0
    salt = nr.random(o.shape) < 0.0005
    o[salt] = 255
    return o, cls


def _grow_hollow(img, cls, nr, kx=(2, 5), ky=(1, 3)):
    """Hollow heads wider and heavier (oldprint): ink grows sideways and at
    top/bottom inside each hollow head's box; the hole shrinks to a slit.
    kx, ky: integer ranges [lo, hi) of the per-head erosion kernel."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 16).astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if w < 4 or h < 3:
            continue
        pad = 3
        y0, y1 = max(0, y - pad), min(img.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(img.shape[1], x + w + pad)
        sub = img[y0:y1, x0:x1]
        kx_ = int(nr.integers(*kx))
        ky_ = int(nr.integers(*ky))
        grown = cv2.erode(sub, np.ones((ky_, kx_), np.uint8))
        inside = (lab[y0:y1, x0:x1] == i)
        near = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        new = near & (grown < 128) & (sub >= 128)
        sub[new] = grown[new]
        c = cls[y0:y1, x0:x1]
        c[new & (c == 0)] = 16
    return img, cls


def apply_oldprint(img, cls, rng):
    """Early-19th-c. engraving scanned 1-bit (Mozart Requiem IMSLP26746, 30
    Nov): 4 px staff lines at a 23 px staff space, hollow heads as wide flat
    ovals with heavy top and bottom (v5 found a head at 25 % of homr's half
    and whole notes there, the rest went to beam/slur/tie/staff), stem
    tremolo strokes, thin stems broken by the threshold.  Labels follow the
    added ink.  Returns (img, cls)."""
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    nr = np.random.default_rng(seed)
    img = img.copy()
    cls = cls.copy()
    img, cls = _grow_hollow(img, cls, nr)
    if nr.random() < 0.6:
        img, cls = _stem_strokes(img, cls, nr, nr.uniform(0.1, 0.5))
    # general ink spread (heavy engraving): labels to the nearest ink class
    if nr.random() < 0.8:
        img, cls = thicken_pair(img, cls, rng)
    # 1-bit at a varying threshold after a little blur: a low threshold
    # breaks hairline stems and thins lines, a high one fills holes
    o = img.astype(np.float32)
    o = cv2.GaussianBlur(o, (0, 0), nr.uniform(0.4, 1.2))
    t = nr.uniform(90, 175)
    o = np.where(o < t, 0, 255).astype(np.uint8)
    speck = nr.random(o.shape) < 0.0005
    o[speck] = 0
    salt = nr.random(o.shape) < 0.0005
    o[salt] = 255
    return o, cls


# 'general' (1 Dec): one variant for every print style instead of choosing
# phone / oldprint / reqprint per work.  Every crop draws its own parameters
# from wide continuous ranges spanning the union of those styles:
#   hollow-head shape on a continuum t in [0, 1]: t = 0 is LilyPond-like
#   (~1.3 sp wide, ~1.0 high, axis tilted ~20 deg, tilted oval hole), t = 1
#   the wide flat 19th-c. head (2.05 sp, 0.78 high, no tilt, slit hole);
#   outline weights, staff-line thickening, stem tremolo strokes anywhere on
#   the stem, ink spread, blur, 1-bit at any threshold, phone-photo effects
#   (also on top of a 1-bit print: a photo of an old score).
GEN_HEAD_P = 0.7         # share of crops whose hollow heads are changed
GEN_REDRAW_P = 0.6       # ... of those: redrawn (else grown in place)


def _lerp(a, b, t):
    return a + (b - a) * t


def _gen_heads(img, cls, nr):
    """Redraw every hollow head (class 16) with one crop-wide style t ~ U(0,1)
    plus per-head jitter (see the 'general' comment).  Works in a window
    around each head (cost ~ heads, not page size).  Heads touching the
    image border (cut by the window) are left alone.  The ring is anchored
    at the stem side, staff/ledger rows through the old head are restored."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 16).astype(np.uint8), 8)
    H, W = cls.shape
    t = nr.uniform(0.0, 1.0)
    side_c = nr.uniform(0.12, 0.38)               # crop-wide outline weights
    share_c = nr.uniform(0.4, 0.72)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if w < 5 or h < 4 or a < 12 or x <= 0 or y <= 0 or \
                x + w >= W or y + h >= H:
            continue
        sp = h / 1.05
        nw = sp * (_lerp(1.25, 1.95, t) + nr.uniform(-0.06, 0.10))
        nh = sp * (_lerp(1.02, 0.80, t) + nr.uniform(-0.04, 0.04))
        tilt = _lerp(nr.uniform(14, 30), nr.uniform(-2, 2), min(1.0, t * 1.3))
        tilt_in = tilt + _lerp(nr.uniform(8, 25), 0.0, min(1.0, t * 1.3))
        side = max(1.5, sp * side_c * nr.uniform(0.85, 1.15))
        slit = sp * (_lerp(0.46, 0.30, t) + nr.uniform(-0.12, 0.06))
        tb = max(2.0, nh - slit)
        share_top = min(0.8, max(0.3, share_c + nr.uniform(-0.06, 0.06)))
        top, bot = tb * share_top, tb * (1 - share_top)
        y0w, y1w = max(0, y - 3), min(H, y + h + 3)
        stem = cls[y0w:y1w] == 3
        lt = stem[:, max(0, x - 2):x + 2].any()
        rt = stem[:, x + w - 2:min(W, x + w + 2)].any()
        cy = y + h / 2.0
        # the rotated outer box is wider than nw: anchor by its half extent
        th = math.radians(tilt)
        ax, ay = nw / 2.0, nh / 2.0
        hx = math.sqrt((ax * math.cos(th)) ** 2 + (ay * math.sin(th)) ** 2)
        if rt and not lt:
            cx = x + w - hx
        elif lt and not rt:
            cx = x + hx
        else:
            cx = x + w / 2.0
        # window holding old and new head
        r = int(math.ceil(max(hx, w) + 4))
        wx0 = max(0, min(int(cx) - r, x - 1))
        wx1 = min(W, max(int(cx) + r + 1, x + w + 1))
        wy0 = max(0, min(int(cy) - r, y - 1))
        wy1 = min(H, max(int(cy) + r + 1, y + h + 1))
        wi, wc = img[wy0:wy1, wx0:wx1], cls[wy0:wy1, wx0:wx1]
        m = lab[wy0:wy1, wx0:wx1] == i
        wi[m] = 255
        wc[m] = 0
        for row in range(y, y + h):
            l = cls[row, max(0, x - 3):x]
            rr = cls[row, x + w:min(W, x + w + 3)]
            for k in (1, 17):
                if (l == k).any() and (rr == k).any():
                    seg = m[row - wy0]
                    wi[row - wy0, seg] = 0
                    wc[row - wy0, seg] = k
        yg, xg = np.mgrid[wy0:wy1, wx0:wx1].astype(np.float32)
        xs, ys = xg - cx, yg - cy
        c, s = math.cos(th), math.sin(th)
        u, v = xs * c + ys * s, -xs * s + ys * c
        outer = (u / ax) ** 2 + (v / ay) ** 2 <= 1.0
        ti = math.radians(tilt_in)
        ci, si = math.cos(ti), math.sin(ti)
        ui, vi = xs * ci + ys * si, -xs * si + ys * ci
        ix = max(0.5, ax - side)
        iy = np.where(vi < 0, max(0.6, ay - top), max(0.6, ay - bot))
        inner = (ui / ix) ** 2 + (vi / iy) ** 2 <= 1.0
        ring = outer & ~inner
        wi[ring] = 0
        wc[ring] = 16
        hole = inner & outer & (wc != 1) & (wc != 17)
        wi[hole] = 255
        wc[hole] = 0
    return img, cls


def _gen_strokes(img, cls, nr, share):
    """Stem tremolo strokes, the union of _stem_strokes and _req_strokes:
    1-3 slanted bars anywhere between 0.3 and 0.85 of the stem from its
    head, 0.9-1.6 sp long, 0.2-0.5 sp thick; labelled 'script' (7)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((cls == 3).astype(np.uint8), 8)
    H, W = cls.shape
    heads = (cls == 2) | (cls == 16)
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        if h < 25 or w > 6 or nr.random() > share:
            continue
        sp = h / 3.5
        top_head = heads[max(0, y - 3):y + 4, max(0, x - 8):x + w + 8].any()
        bot_head = heads[max(0, y + h - 4):min(H, y + h + 3), max(0, x - 8):x + w + 8].any()
        f = nr.uniform(0.3, 0.85)
        if bot_head and not top_head:
            f = 1.0 - f
        cx = x + w / 2.0
        cy = y + h * f
        half = sp * nr.uniform(0.45, 0.8)
        th = sp * nr.uniform(0.2, 0.5)
        slope = nr.uniform(0.3, 0.6)
        k = int(nr.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        gap = sp * nr.uniform(0.55, 0.8)
        for j in range(k):
            yc = cy + (j - (k - 1) / 2) * gap
            pts = np.array([[cx - half, yc + slope * half],
                            [cx + half, yc - slope * half],
                            [cx + half, yc - slope * half + th],
                            [cx - half, yc + slope * half + th]], np.int32)
            cv2.fillPoly(img, [pts], 0)
            cv2.fillPoly(cls, [pts], 7)
    return img, cls


def apply_general(img, cls, rng, page=None):
    """'general' crop variant: per-crop random style (see the comment above
    GEN_HEAD_P).  page=(page_h, page_w, x0) is passed on to apply_phone for
    a window of a page.  Returns (img, cls)."""
    seed = rng.randrange(2 ** 31) if rng is not None else 0
    nr = np.random.default_rng(seed)
    img = img.copy()
    cls = cls.copy()
    if nr.random() < GEN_HEAD_P:
        if nr.random() < GEN_REDRAW_P:
            img, cls = _gen_heads(img, cls, nr)
        else:      # heavy heads of the print's own shape (Ricordi-like)
            img, cls = _grow_hollow(img, cls, nr, (1, 5), (1, 3))
    if nr.random() < 0.45:
        # staff and ledger lines 1.5-2.5x as thick
        k = int(nr.integers(2, 5))
        ln = ((cls == 1) | (cls == 17)).astype(np.uint8)
        grown = cv2.dilate(ln, np.ones((k, 1), np.uint8)) > 0
        add = grown & (cls == 0)
        img[add] = 0
        src = cv2.dilate(np.where(cls == 17, 2, ln).astype(np.uint8), np.ones((k, 1), np.uint8))
        cls[add] = np.where(src[add] == 2, 17, 1)
    if nr.random() < 0.45:
        img, cls = _gen_strokes(img, cls, nr, nr.uniform(0.1, 0.8))
    if nr.random() < 0.55:
        img, cls = thicken_pair(img, cls, rng)
    o = img.astype(np.float32)
    binar = nr.random() < 0.45
    if binar:
        o = cv2.GaussianBlur(o, (0, 0), nr.uniform(0.3, 1.2))
        o = np.where(o < nr.uniform(90, 175), 0, 255).astype(np.float32)
        o[nr.random(o.shape) < nr.uniform(0, 0.0008)] = 0
        o[nr.random(o.shape) < nr.uniform(0, 0.0008)] = 255
    elif nr.random() < 0.6:
        o = cv2.GaussianBlur(o, (0, 0), nr.uniform(0.3, 1.0))
    o = np.clip(o, 0, 255).astype(np.uint8)
    if nr.random() < 0.4:
        o, cls = apply_phone(o, cls, rng, page=page)
    elif not binar and nr.random() < 0.4:
        # light scanner grain and JPEG
        f = o.astype(np.float32) + nr.normal(0, nr.uniform(1, 5), o.shape)
        o = np.clip(f, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", o, [cv2.IMWRITE_JPEG_QUALITY,
                                           int(nr.integers(50, 95))])
        if ok:
            o = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return o, cls


GEN_PAD = 48             # context kept around a 'general' window


def palette_code(cls):
    """Coarse class-index map -> 3-channel BGR image whose pixels encode the
    class as far-apart gray levels (paper 255).  Degrading THIS with the
    same seeded rng as the archived variant reproduces the exact warp of
    its labels."""
    code = np.full(cls.shape, 255, np.uint8)
    for c in range(1, len(PIX_CLASSES)):
        code[cls == c] = 30 + c * 18          # 48..228, spacing 18
    return cv2.merge([code, code, code])


def palette_decode(img):
    """Degraded code image -> coarse class-index map (nearest code)."""
    codes = [255] + [30 + c * 18 for c in range(1, len(PIX_CLASSES))]
    g = img.mean(axis=2) if img.ndim == 3 else img
    flat = g.reshape(-1).astype(np.int32)
    pal = np.array(codes, np.int32).reshape(1, -1)
    idx = np.abs(flat[:, None] - pal).argmin(1).astype(np.uint8)
    lut = np.zeros(256, np.uint8)
    for i, c in enumerate(codes):
        lut[c] = 0 if c == 255 else i          # i == the coarse class here
    return lut[idx.reshape(g.shape)]


HALO_CLASSES = (1, 3, 10, 13)  # staff, stem, structure, beam: grey/dark
HALO_AREA = 6                  # palette entries antialiased edges fall onto


def clean_halos(cls):
    """Antialiased edges of black text and red noteheads pass through the
    staff grey / structure grey / stem dark-red palette entries, leaving
    1-3 px specks of the wrong class (12% of staff, 6% of structure, 4% of
    stem/beam pixels).  Reassign every speck < HALO_AREA px of those classes
    to the nearest real ink pixel's class (<= 2 px away), else paper."""
    noise = np.zeros(cls.shape, bool)
    # halo sources: black text and red noteheads; a component hugging them
    # (>= 80% of its pixels within 1 px) is their antialiased outline, e.g.
    # the structure-grey rim around bold title letters
    near_src = cv2.dilate(((cls == 11) | (cls == 2)).astype(np.uint8),
                          np.ones((3, 3), np.uint8)).astype(np.float64)
    for k in HALO_CLASSES:
        n, lab, st, _ = cv2.connectedComponentsWithStats(
            (cls == k).astype(np.uint8), 8)
        if n > 1:
            area = st[:, cv2.CC_STAT_AREA]
            hug = np.bincount(lab.ravel(), weights=near_src.ravel(),
                              minlength=n)
            bad = np.flatnonzero((area < HALO_AREA) | (hug >= 0.8 * area))
            bad = bad[bad > 0]
            noise |= np.isin(lab, bad)
    if not noise.any():
        return cls
    src = ((cls > 0) & ~noise)
    # distance to the nearest src pixel, with its index
    dist, lab = cv2.distanceTransformWithLabels(
        (~src).astype(np.uint8), cv2.DIST_L2, 3,
        labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(src)
    lut = np.zeros(lab.max() + 1, np.uint8)
    # DIST_LABEL_PIXEL labels zero pixels 1..N in row-major order
    lut[1:len(ys) + 1] = cls[ys, xs]
    out = cls.copy()
    fill = lut[lab[noise]]
    fill[dist[noise] > 2] = 0
    out[noise] = fill
    return out


def promote(cls, base, mask, new):
    """Every connected component of class `base` that contains a mask pixel
    becomes class `new` (the pass-2 masks can miss part of a glyph where it
    overlaps other ink; the pass-1 component carries the full extent)."""
    n, lab = cv2.connectedComponents((cls == base).astype(np.uint8), 8)
    if n <= 1 or not mask.any():
        return cls
    hit = np.zeros(n, bool)
    hit[np.unique(lab[mask & (lab > 0)])] = True
    hit[0] = False
    cls[hit[lab]] = new
    return cls


def class_map(rec, shape):
    """Class-index map of a page at the clean render's shape, cached beside
    the color render (<color>.cls4.png; the palette match is the dominant
    per-crop cost).  v4: pass-1 palette (stem and beam/flag colors kept
    apart) + halo cleaning, then the pass-2 masks (<color>.m2.png from
    synth_color.py --mask2) promote slur->tie, beam->flag and
    notehead->notehead_hollow component-wise.  Pages without a pass-2 mask
    keep slur/beam/notehead (no tie/flag/hollow labels)."""
    cache = rec["color_png"][:-4] + ".cls4.png"
    cls = cv2.imread(cache, cv2.IMREAD_GRAYSCALE) \
        if os.path.exists(cache) else None
    if cls is None or cls.shape != tuple(shape):
        col = cv2.imread(rec["color_png"])
        if col is None:
            return None
        m2 = cv2.imread(rec["color_png"][:-4] + ".m2.png",
                        cv2.IMREAD_GRAYSCALE)
        if m2 is not None and m2.shape != col.shape[:2]:
            m2 = None
        cls = clean_halos(color_to_class(col))
        if m2 is not None:
            cls = promote(cls, 12, m2 == 1, 15)          # tie
            cls = promote(cls, 13, m2 == 2, 14)          # flag
            cls = promote(cls, 2, m2 == 3, 16)           # hollow head
        if cls.shape != tuple(shape):
            cls = cv2.resize(cls, (shape[1], shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        try:                 # atomic: other processes read this cache
            tmp = cache[:-4] + f".tmp{os.getpid()}.png"
            cv2.imwrite(tmp, cls)
            os.replace(tmp, cache)
        except (cv2.error, OSError):
            pass
    return cls


def promote_kinds(cls, m3):
    """v4 class map + pass-3 kind map (synth_color.mask3_planes) -> v5 map.
    Every connected component of a pass-1 class takes the majority kind of
    its coloured pixels (antialiased rims of the colour pass carry no or a
    slightly off hue, the component's shape comes from pass 1).  A component
    needs >= 25 % coloured pixels of the kinds allowed for its class; if two
    kinds share it (glyphs touching, e.g. a natural against a sharp), each
    pixel takes the kind of the nearest coloured pixel."""
    out = cls.copy()
    # the octave 8 hangs on its clef (one pass-1 component, both
    # 'structure'): it is taken pixel-wise — its own colour plus the
    # uncoloured rim within 2 px — before the components vote
    eight = m3 == 7
    if eight.any():
        near = cv2.dilate(eight.astype(np.uint8), np.ones((5, 5), np.uint8))
        eight = ((near > 0) & ((m3 == 7) | (m3 == 0))
                 & ((cls == 10) | (cls == 11)))
        out[eight] = 21
    for base, table in M3_PROMOTE.items():
        bm = (cls == base) & (out != 21)
        if not bm.any():
            continue
        allowed = np.zeros(256, np.uint8)
        for k in table:
            allowed[k] = k
        kind = allowed[m3]
        kind[~bm] = 0
        if not kind.any():
            continue
        n, lab = cv2.connectedComponents(bm.astype(np.uint8), 8)
        cnt = np.bincount(lab.ravel().astype(np.int64) * 13 + kind.ravel(),
                          minlength=n * 13).reshape(n, 13)
        area = cnt.sum(1)
        col = cnt[:, 1:]
        tot = col.sum(1)
        top = col.argmax(1) + 1
        enough = (tot >= 0.25 * area) & (tot >= 4)
        enough[0] = False
        whole = enough & (col.max(1) >= 0.85 * tot)
        lut = np.zeros(13, np.uint8)
        for k, c in table.items():
            lut[k] = c
        new = np.where(whole, lut[top], 0).astype(np.uint8)
        hit = new[lab]
        out[hit > 0] = hit[hit > 0]
        mixed = enough & ~whole
        if mixed.any():
            mm = mixed[lab]
            src = (kind > 0) & mm
            _d, near = cv2.distanceTransformWithLabels(
                (~src).astype(np.uint8), cv2.DIST_L2, 3,
                labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(src)
            klut = np.zeros(near.max() + 1, np.uint8)
            klut[1:len(ys) + 1] = kind[ys, xs]
            out[mm] = lut[klut[near[mm]]]
    return out


def class_map5(rec, shape):
    """v5 class map (PIX_CLASSES_V5) at the clean render's shape, cached as
    <color>.cls5.png: the v4 map (class_map, cache untouched) with the
    pass-3 kind mask <color>.m3.png (synth_color.py --mask3) promoted
    component-wise.  None when the page has no pass-3 mask: a v5 model must
    not see old labels for the split classes."""
    cache = rec["color_png"][:-4] + ".cls5.png"
    cls = cv2.imread(cache, cv2.IMREAD_GRAYSCALE) \
        if os.path.exists(cache) else None
    if cls is not None and cls.shape == tuple(shape):
        return cls
    m3 = cv2.imread(rec["color_png"][:-4] + ".m3.png", cv2.IMREAD_GRAYSCALE)
    if m3 is None:
        return None
    cls4 = class_map(rec, shape)
    if cls4 is None:
        return None
    if m3.shape != cls4.shape:
        if abs(m3.shape[0] - cls4.shape[0]) > 4 or \
                abs(m3.shape[1] - cls4.shape[1]) > 4:
            return None
        m3 = cv2.resize(m3, (cls4.shape[1], cls4.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    cls = promote_kinds(cls4, m3)
    try:
        tmp = cache[:-4] + f".tmp{os.getpid()}.png"
        cv2.imwrite(tmp, cls)
        os.replace(tmp, cache)
    except (cv2.error, OSError):
        pass
    return cls


def boxes5_of(cls):
    """[[class, x, y, w, h], ...] of the RARE5 components of a v5 map."""
    out = []
    for c in RARE5:
        m = (cls == c).astype(np.uint8)
        if not m.any():
            continue
        if c in (23, 24, 25):      # one box per key signature, not per glyph
            m = cv2.dilate(m, np.ones((1, 25), np.uint8))
        n, _lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in st[k])
            if area >= 12:
                out.append([c, x, y, w, h])
    return out


def label_map(rec, shape):
    """Label map of the active version (set_labels)."""
    return class_map5(rec, shape) if LABELS in ("v5", "v6") \
        else class_map(rec, shape)


def warp_labels_like(cls, variant, seed, hw):
    """Apply degrade.photo/scan's geometric transforms to a label map by
    replicating their rng draws (same seed -> same transform).  Brightness,
    blur, noise and JPEG change no geometry.  hw = (h, w) of the SOURCE
    page the archived variant was degraded from.  Returns (labels, M) with
    M the 3x3 clean->variant point transform (used to move a rare-class
    crop centre onto the degraded page)."""
    h, w = hw
    rng = np.random.default_rng(seed)
    if variant == "photo":
        pad = int(0.06 * w)
        H, W = h + 2 * pad, w + 2 * pad
        lab = cv2.copyMakeBorder(cls, pad, pad, pad, pad,
                                 cv2.BORDER_CONSTANT, value=0)
        corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        moved = (corners + rng.uniform(-0.035, 0.035, (4, 2))
                 * [W, H]).astype(np.float32)
        P = cv2.getPerspectiveTransform(corners, moved)
        lab = cv2.warpPerspective(lab, P, (W, H),
                                  flags=cv2.INTER_NEAREST, borderValue=0)
        turn = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-3, 3),
                                       0.97)
        lab = cv2.warpAffine(lab, turn, (W, H), flags=cv2.INTER_NEAREST,
                             borderValue=0)
        T = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], np.float64)
        R = np.vstack([turn, [0, 0, 1]])
        return lab, R @ P @ T
    else:                                   # scan: rotate, then 0.75x
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5),
                                       1)
        lab = cv2.warpAffine(cls, turn, (w, h), flags=cv2.INTER_NEAREST,
                             borderValue=0)
        lab = cv2.resize(lab, None, fx=0.75, fy=0.75,
                         interpolation=cv2.INTER_NEAREST)
        S = np.diag([0.75, 0.75, 1.0])
        return lab, S @ np.vstack([turn, [0, 0, 1]])


def rotate_pair(img, cls, deg):
    """Rotate image (white border) and labels (paper border) together about
    the page centre, keeping the page size (rotation sweep / augmentation)."""
    if not deg:
        return img, cls
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderValue=255)
    cls = cv2.warpAffine(cls, M, (w, h), flags=cv2.INTER_NEAREST,
                         borderValue=0)
    return img, cls


def pick_window(h, w, size, rng, center=None, pos=None):
    """Top-left (y0, x0) of a size x size window on an h x w page.
    center=(cx, cy) centres it on a point (rare-class sampling); pos=(fx,
    fy) in [0, 1] places it deterministically (evaluation); otherwise it is
    uniform random.  Everything is clamped to the page."""
    my, mx = max(0, h - size), max(0, w - size)
    if center is not None:
        y0, x0 = int(center[1]) - size // 2, int(center[0]) - size // 2
    elif pos is not None or rng is None:
        fx, fy = pos if pos is not None else (0.5, 0.5)
        y0, x0 = int(round(fy * my)), int(round(fx * mx))
    else:
        y0 = rng.randrange(my + 1)
        x0 = rng.randrange(mx + 1)
    return min(max(0, y0), my), min(max(0, x0), mx)


def thicken_pair(img, cls, rng):
    """Heavier engraving: grow the ink by 1-2 px (real 19th-c. prints have
    3-5 px staff lines at a 14-22 px staff space; the LilyPond renders 1-2
    px).  New ink pixels take the class of the nearest labelled ink."""
    kx, ky = rng.choice(((2, 2), (3, 3), (1, 2), (1, 3), (2, 1)))
    img2 = cv2.erode(img, np.ones((ky, kx), np.uint8))
    new = (img2 < 200) & (cls == 0)
    if not new.any():
        return img2, cls
    src = cls > 0
    dist, lab = cv2.distanceTransformWithLabels(
        (~src).astype(np.uint8), cv2.DIST_L2, 3,
        labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(src)
    lut = np.zeros(lab.max() + 1, np.uint8)
    lut[1:len(ys) + 1] = cls[ys, xs]
    out = cls.copy()
    fill = lut[lab[new]]
    fill[dist[new] > 3] = 0
    out[new] = fill
    return img2, out


def make_page(rec, variant, rng, center=None, rot=0.0, rot_aug=0.0,
              thicken=0.0, win=None):
    """(full-page image, class map, mapped center) for a corpus page under one rendering
    variant.  center=(cx, cy) (clean-render coordinates) centres the crop on
    a rare-class box; pos=(fx, fy) places it deterministically; rot rotates
    page+labels by a fixed angle (sweep), rot_aug by a random ±angle
    (training augmentation, clean/1bit variants only — scan/photo already
    carry degrade's own rotation).

    Label geometry: clean/1bit labels come straight from the color render
    (identical single-page geometry); scan/photo labels get degrade's
    geometric transforms replicated with the archived file's seed
    (warp_labels_like) and are resampled to the archived page's shape.
    The variant is built for the WHOLE page and cropped afterwards, so a
    window can land anywhere on any variant (earlier versions cropped
    scan/photo at the top-left corner only)."""
    clean = cv2.imread(rec["png"], cv2.IMREAD_GRAYSCALE)
    if clean is None:
        return None
    cls_full = label_map(rec, clean.shape)
    if cls_full is None:
        return None
    if variant in ("scan", "photo"):
        import zlib
        base = os.path.basename(rec["png"])[:-4]
        seed = zlib.crc32(f"{variant}/{base}".encode())
        vpng = rec["png"].replace("/clean/", f"/{variant}/")
        if os.path.exists(vpng):
            imgv = cv2.imread(vpng, cv2.IMREAD_GRAYSCALE)
            if imgv is None:
                return None
        else:
            _sys_path = os.path.normpath(os.path.join(
                GEMEINFREI, "..", "..", "..", "sheetscan", "bench"))
            if _sys_path not in sys.path:
                sys.path.insert(0, _sys_path)
            import degrade
            drng = np.random.default_rng(seed)
            # degrade expects BGR (synth_corpus passes the BGR render)
            bgr = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
            imgv = degrade.photo(bgr, drng) if variant == "photo" \
                else degrade.scan(bgr, drng)
            if imgv.ndim == 3:
                imgv = cv2.cvtColor(imgv, cv2.COLOR_BGR2GRAY)
        lab, M = warp_labels_like(cls_full, variant, seed, clean.shape)
        # the archived page may differ ±px from my replicate (INTER_AREA vs
        # NEAREST rounding): resample labels to its exact shape
        if lab.shape[:2] != imgv.shape[:2]:
            sy = imgv.shape[0] / lab.shape[0]
            sx = imgv.shape[1] / lab.shape[1]
            lab = cv2.resize(lab, (imgv.shape[1], imgv.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
            M = np.diag([sx, sy, 1.0]) @ M
        if center is not None:
            q = M @ np.array([center[0], center[1], 1.0])
            center = (q[0] / q[2], q[1] / q[2])
        cls_out = lab
    else:
        imgv = clean
        cls_out = cls_full
        if rng is not None and rng.random() < 0.5:
            # scale jitter only for the variants built from the clean render
            f = rng.uniform(*SCALE_JITTER)
            hh, ww = clean.shape
            nh, nw = max(64, int(hh * f)), max(64, int(ww * f))
            imgv = cv2.resize(imgv, (nw, nh), interpolation=cv2.INTER_AREA)
            cls_out = cv2.resize(cls_out, (nw, nh),
                                 interpolation=cv2.INTER_NEAREST)
            if center is not None:
                center = (center[0] * nw / ww, center[1] * nh / hh)
        if rot_aug and rng is not None:
            imgv, cls_out = rotate_pair(imgv, cls_out,
                                        rng.uniform(-rot_aug, rot_aug))
        if thicken and rng is not None and rng.random() < thicken:
            imgv, cls_out = thicken_pair(imgv, cls_out, rng)
        page = None
        if variant == "general" and win:
            # 'general' works on the crop window plus GEN_PAD context, not
            # the whole page: pick the window here (make_pair then lands on
            # it again through the returned centre)
            H, W = imgv.shape[:2]
            y0, x0 = pick_window(H, W, win, rng, center=center)
            ey0, ex0 = max(0, y0 - GEN_PAD), max(0, x0 - GEN_PAD)
            ey1, ex1 = min(H, y0 + win + GEN_PAD), min(W, x0 + win + GEN_PAD)
            imgv = imgv[ey0:ey1, ex0:ex1]
            cls_out = cls_out[ey0:ey1, ex0:ex1]
            center = (x0 - ex0 + win // 2, y0 - ey0 + win // 2)
            page = (H, W, ex0)
        if variant in ("1bit", "1bitphoto"):
            imgv = apply_1bit(imgv, rng, dirty=(variant == "1bitphoto"))
        elif variant == "1bitworn":
            imgv = apply_worn(imgv, rng)
        elif variant == "phone":
            imgv, cls_out = apply_phone(imgv, cls_out, rng)
        elif variant == "oldprint":
            imgv, cls_out = apply_oldprint(imgv, cls_out, rng)
        elif variant == "reqprint":
            imgv, cls_out = apply_reqprint(imgv, cls_out, rng)
        elif variant == "general":
            imgv, cls_out = apply_general(imgv, cls_out, rng, page=page)
    imgv, cls_out = rotate_pair(imgv, cls_out, rot)
    return imgv, cls_out, center


def make_pair(rec, variant, rng, size=256, center=None, pos=None, rot=0.0,
              rot_aug=0.0, thicken=0.0):
    """make_page() cropped to one size x size training/eval window."""
    page = make_page(rec, variant, rng, center=center, rot=rot,
                     rot_aug=rot_aug, thicken=thicken,
                     win=size if pos is None and not rot else None)
    if page is None:
        return None
    imgv, cls_out, center = page
    # one crop for every variant, then pad to size x size, paper white
    H, W = imgv.shape[:2]
    y0, x0 = pick_window(H, W, size, rng, center=center, pos=pos)
    imgv = imgv[y0:y0 + size, x0:x0 + size]
    cls_out = cls_out[y0:y0 + size, x0:x0 + size]
    padv, padh = max(0, size - imgv.shape[0]), max(0, size - imgv.shape[1])
    if padv or padh:
        imgv = cv2.copyMakeBorder(imgv, 0, padv, 0, padh,
                                  cv2.BORDER_CONSTANT, value=255)
        cls_out = cv2.copyMakeBorder(cls_out, 0, padv, 0, padh,
                                     cv2.BORDER_CONSTANT, value=0)
    assert imgv.shape == (size, size), f"crop {imgv.shape}"
    return (torch.from_numpy((imgv.astype(np.float32) / 255 - 0.5) * 2)[None],
            torch.from_numpy(cls_out.astype(np.int64)))


def movement_of(rec):
    """'clean/21-S/m21-S-b001' -> 21."""
    return int(rec["id"].split("/")[1].split("-")[0])


def split_by_movement(recs, every=5):
    """Detector validation split: whole MOVEMENTS (every 5th train movement
    by number), never pages — the corpus holds rep/aug variants of the same
    bars, so a page-level split leaks near-duplicates into validation.  The
    plan's heldout movements (1/5/12/23) are not in the synthetic corpus at
    all (synth_mvts.sh), so this is a split inside the train movements."""
    mvts = sorted({movement_of(r) for r in recs})
    val = set(mvts[::every])
    return ([r for r in recs if movement_of(r) not in val],
            [r for r in recs if movement_of(r) in val], sorted(val))


def iou_per_class(pred, truth, k):
    inter = sum(((pred == k) & (truth == k)).flatten().sum().item()
                for pred, truth in zip(pred, truth))
    union = sum(((pred == k) | (truth == k)).flatten().sum().item()
                for pred, truth in zip(pred, truth))
    return inter / union if union else None


def evaluate(model, samples, tag):
    model.eval()
    torch.set_grad_enabled(False)
    per = {}
    with torch.no_grad():
        for im, cls in samples:
            pred = model(im[None]).argmax(1)[0]
            for k in range(1, len(classes())):
                inter = ((pred == k) & (cls == k)).sum().item()
                union = ((pred == k) | (cls == k)).sum().item()
                if union:
                    a = per.setdefault(k, [0, 0])
                    a[0] += inter
                    a[1] += union
    torch.set_grad_enabled(True)
    row = {classes()[k]: round(v[0] / v[1], 3)
           for k, v in per.items() if v[1]}
    print(f"  {tag}: " + " ".join(f"{k}={v}" for k, v in row.items()))
    return {"tag": tag, "iou": row}


EVAL_POS = ((0.0, 0.5), (0.5, 0.5), (1.0, 0.5))   # left / middle / right
ROT_SWEEP = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
ALL_VARIANTS = ("clean", "scan", "photo", "1bit", "1bitphoto")
VARIANT_W = {"clean": 0.3, "scan": 0.2, "photo": 0.2, "1bit": 0.2,
             "1bitphoto": 0.1, "1bitworn": 0.15, "phone": 0.3, "oldprint": 0.3,
             "reqprint": 0.3, "general": 0.3}


def eval_samples(held, var, rot=0.0):
    out = []
    for rec in held:
        for pos in EVAL_POS:
            s = make_pair(rec, variant=var, rng=None, pos=pos, rot=rot)
            if s is not None:
                out.append(s)
    return out


RARE = {3, 4, 5, 6, 7, 8, 12}   # synth_color FINE ids: accidental, rest, dot,
                                # script, breathe, dynamic, slur/tie


def _crop_worker(job):
    """One process's share of sample_crops (uint8 crops)."""
    train_recs, variants, n, seed, rot_aug, thicken = job
    rng = random.Random(seed)
    # rare-class sampling: half the crops are centred on a random box of a
    # rare class (the page is the box's own page, so the centring applies);
    # the rest come from pages drawn in proportion to width — a 150-space
    # system page holds ~3x the music of a short page
    rare_boxes = [(rec, b) for rec in train_recs
                  for b in rec.get("boxes", []) if b[0] in RARE]
    # v5: 15 % of the crops are centred on a clef / key signature / time
    # signature / double or repeat bar line, the kind drawn first so the
    # rare kinds (C clefs, naturals in a key change) get their share
    rare5 = {}
    if LABELS in ("v5", "v6"):
        for rec in train_recs:
            for b in rec.get("boxes5", []):
                rare5.setdefault(b[0], []).append((rec, b))
    kinds5 = sorted(rare5)
    page_w = [max(1.0, r["size"][1] / 1000) for r in train_recs]
    wts = [VARIANT_W.get(v, 0.1) for v in variants]
    imgs, clss = [], []
    tries = 0
    while len(imgs) < n and tries < n * 6:
        tries += 1
        var = rng.choices(variants, wts)[0]
        center = None
        u = rng.random() if kinds5 else 1.0
        if u < 0.15:
            lst = rare5[kinds5[rng.randrange(len(kinds5))]]
            rec, bb = lst[rng.randrange(len(lst))]
            center = (bb[1] + bb[3] // 2 + rng.randint(-70, 70),
                      bb[2] + bb[4] // 2 + rng.randint(-40, 40))
        elif rare_boxes and rng.random() < (0.5 if not kinds5 else 0.41):
            rec, bb = rare_boxes[rng.randrange(len(rare_boxes))]
            center = (bb[1] + bb[3] // 2, bb[2] + bb[4] // 2)
        else:
            rec = rng.choices(train_recs, page_w)[0]
        s = make_pair(rec, var, rng, size=256, center=center,
                      rot_aug=rot_aug, thicken=thicken)
        if s is not None:
            imgs.append(((s[0][0] / 2 + 0.5) * 255).round().to(torch.uint8))
            clss.append(s[1].to(torch.uint8))
    return imgs, clss, len(rare_boxes) + sum(len(v) for v in rare5.values())


def sample_crops(train_recs, variants, n, seed, rot_aug, thicken, workers=1):
    """n training crops as (uint8 images [n,256,256], uint8 classes, desc)."""
    per = [n // workers + (i < n % workers) for i in range(workers)]
    jobs = [(train_recs, variants, k, seed * 7919 + i, rot_aug, thicken)
            for i, k in enumerate(per)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(_crop_worker, jobs)
    else:
        res = [_crop_worker(jobs[0])]
    imgs = [x for r in res for x in r[0]]
    clss = [x for r in res for x in r[1]]
    desc = (f"variants {variants}, scale jitter {SCALE_JITTER}, rot-aug "
            f"±{rot_aug}°, thicken {thicken}, {res[0][2]} rare-class boxes "
            f"for centring")
    return torch.stack(imgs), torch.stack(clss), desc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        s = sub.add_parser(name)
        s.add_argument("--synth", default=os.path.join(WORK, "synth"))
        s.add_argument("--out", default=os.path.join(WORK, "synth", "model"))
        s.add_argument("--epochs", type=int, default=6)
        s.add_argument("--crops", type=int, default=4000)
        s.add_argument("--limit", type=int, default=0,
                       help="pages to consider (0 = all)")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--ch", type=int, default=16, help="UNet base width")
        s.add_argument("--norm", action="store_true",
                       help="BatchNorm in every block (use with --depth 5)")
        s.add_argument("--lr", type=float, default=2e-3)
        s.add_argument("--clip", type=float, default=0.0,
                       help="gradient-norm clip (0 = off)")
        s.add_argument("--depth", type=int, default=3,
                       help="UNet resolution levels (5 for ~190 px context)")
        s.add_argument("--variants", default=",".join(ALL_VARIANTS),
                       help="training variants (comma list)")
        s.add_argument("--rot-aug", type=float, default=0.0,
                       help="random ±deg rotation of clean/1bit crops")
        s.add_argument("--thicken", type=float, default=0.0,
                       help="probability of 1-2 px stroke thickening of "
                            "clean/1bit crops")
        s.add_argument("--eval-pages", type=int, default=120,
                       help="validation pages scored (3 windows each)")
        s.add_argument("--threads", type=int, default=8)
        s.add_argument("--save-crops", default=None,
                       help="generate the training crops (in parallel), save "
                            "them as one uint8 .pt file and exit — for "
                            "training on a machine without the corpus")
        s.add_argument("--load-crops", default=None,
                       help="train on --save-crops files instead of sampling "
                            "(comma list; FILE:N keeps a random N of a file)")
        s.add_argument("--workers", type=int, default=8,
                       help="processes for --save-crops")
        s.add_argument("--device", default="cpu",
                       help="cpu or cuda (ROCm builds also say cuda)")
        s.add_argument("--batch", type=int, default=16)
        s.add_argument("--amp", action="store_true",
                       help="bf16 autocast on the GPU")
        s.add_argument("--no-eval", action="store_true",
                       help="stop after saving the checkpoint")
        s.add_argument("--labels", default=None, choices=("v4", "v5", "v6"),
                       help="label version: v4 = 17 classes (default), v5 = "
                            "32 reader classes (needs synth_color.py --mask3 "
                            "and --cls5); with --load-crops the crop file's "
                            "own version is used")
        s.add_argument("--init", default=None,
                       help="start from the weights of this model file "
                            "(fine-tune; same classes, ch, depth, norm)")
        s.add_argument("--resume", action="store_true",
                       help="continue from OUT/ckpt.pt (written after every "
                            "epoch) when it exists: a training run survives "
                            "the machine going away")
    a = ap.parse_args()
    if a.labels:
        set_labels(a.labels)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    recs = load_index(a.synth)
    if a.limit:
        recs = recs[:a.limit]
    train_recs, val_recs, val_mvts = split_by_movement(recs)
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    model_path = os.path.join(a.out, "unet_det.pt")
    variants = tuple(v for v in a.variants.split(",") if v)

    def build():
        m = UNet(cout=len(classes()), ch=a.ch, depth=a.depth, norm=a.norm)
        return m, sum(p.numel() for p in m.parameters())

    if a.cmd == "train":
        # rare-class sampling: half the crops are centred on a random box of
        # a rare class — the page is the box's own page, so the centring
        # always applies.  Box classes are synth_color FINE ids: 3 accidental,
        # 4 rest, 5 dot, 6 script, 7 breathe, 8 dynamic, 12 slur/tie.
        if a.load_crops:
            # FILE[:N] keeps a fixed random N of a file's crops: the crop set
            # stays ~80k (training time) when new variants are added
            parts = []
            for spec in a.load_crops.split(","):
                f, _, nkeep = spec.partition(":")
                b = torch.load(f, weights_only=False)
                parts_labels = b.get("labels", "v4")
                if a.labels and a.labels != parts_labels:
                    sys.exit(f"{f} holds {parts_labels} labels, not "
                             f"{a.labels}")
                if parts and parts_labels != LABELS:
                    sys.exit("crop files of different label versions")
                set_labels(parts_labels)
                if nkeep and int(nkeep) < len(b["img"]):
                    g = torch.Generator().manual_seed(1234)
                    keep = torch.randperm(len(b["img"]), generator=g)[
                        :int(nkeep)]
                    b["img"], b["cls"] = b["img"][keep], b["cls"][keep]
                parts.append(b)
            imgs_u8 = torch.cat([b["img"] for b in parts])
            cls_u8 = torch.cat([b["cls"] for b in parts])
            print(f"{len(imgs_u8)} training crops from {a.load_crops} "
                  f"({parts[0].get('desc', '')})")
            del parts
        else:
            imgs_u8, cls_u8, desc = sample_crops(
                train_recs, variants, a.crops, a.seed, a.rot_aug, a.thicken,
                a.workers if a.save_crops else 1)
            print(f"{len(imgs_u8)} training crops ({desc})")
            if a.save_crops:
                torch.save({"img": imgs_u8, "cls": cls_u8, "desc": desc,
                            "labels": LABELS, "classes": classes(),
                            "val_movements": val_mvts}, a.save_crops)
                print(f"saved -> {a.save_crops}")
                return
        model, n_par = build()
        print(f"UNet parameters: {n_par / 1e6:.3f} M, labels {LABELS} "
              f"({len(classes())} classes); train pages {len(train_recs)}, "
              f"val pages {len(val_recs)} (val movements {val_mvts})",
              flush=True)
        K = len(classes())
        # class weights: inverse sqrt frequency, paper damped, so the ink
        # classes actually get gradient (paper+staff are ~97 % of pixels)
        counts = np.zeros(K, np.int64)
        # v5: more crops for the count, its rare classes are missing from
        # most crops (300 crops left some of them at zero)
        for i in random.sample(range(len(cls_u8)),
                               min(300 if K == len(PIX_CLASSES) else 4000,
                                   len(cls_u8))):
            for k, c in zip(*np.unique(cls_u8[i].numpy(),
                                       return_counts=True)):
                if k < K:                       # 255 = ignore (e11_weak.py crops)
                    counts[k] += c
        w = 1.0 / np.sqrt(np.maximum(counts, 1))
        w[0] = w[0] * 0.1                       # dampen paper further
        # classes absent from the sample (v5: no key cancellation in the
        # corpus) must not set the scale: 1/sqrt(1) would push every real
        # class to the lower clip
        present = counts > 0
        w = w / w[present].mean()
        w[~present] = 1.0
        w = np.clip(w, 0.1, 8.0)                # keep the loss sane
        print("  class weights:",
              {classes()[k]: round(float(w[k]), 2) for k in range(K)})
        dev = torch.device(a.device)
        weight = torch.from_numpy(w.astype(np.float32)).to(dev)
        model.to(dev)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        # label 255 = "no label here" (weak real-page crops, e11_weak.py); synthetic
        # crop files never hold it, so their loss is unchanged
        ce = nn.CrossEntropyLoss(weight=weight, ignore_index=255)
        B = a.batch
        # the crop set lives on the device as uint8 when it fits (40k crops
        # ~5 GB); larger sets stay in (pinned) host memory, batches copied
        on_dev = dev.type == "cpu" or imgs_u8.numel() * 2 < 6e9
        X = imgs_u8.to(dev) if on_dev else imgs_u8.pin_memory()
        Y = cls_u8.to(dev) if on_dev else cls_u8.pin_memory()
        n = len(X)
        import time as _time
        t0 = _time.time()
        ckpt = os.path.join(a.out, "ckpt.pt")
        ep0 = 0
        if a.init and not (a.resume and os.path.exists(ckpt)):
            ik = torch.load(a.init, map_location="cpu", weights_only=False)
            sd = dict(ik["state"])
            own = model.state_dict()
            for k, v in list(sd.items()):
                # a v5 model as the start of a v6 one: the output rows of
                # the new classes start as copies of paper's, 6 logits
                # lower (the start predicts what the v5 model predicts)
                if k in own and v.dim() >= 1 and own[k].shape[1:] == \
                        v.shape[1:] and own[k].shape[0] > v.shape[0]:
                    w = own[k].clone()
                    w[:v.shape[0]] = v
                    w[v.shape[0]:] = v[0]
                    if v.dim() == 1:
                        w[v.shape[0]:] -= 6.0
                    sd[k] = w
                    print(f"  {k}: {tuple(v.shape)} -> {tuple(w.shape)} "
                          f"(new classes from paper)", flush=True)
            model.load_state_dict(sd)
            model.to(dev)
            print(f"  initialised from {a.init}", flush=True)
        if a.resume and os.path.exists(ckpt):
            st = torch.load(ckpt, map_location=dev, weights_only=False)
            if st["n"] != n or st["epochs"] != a.epochs or \
                    st["labels"] != LABELS:
                sys.exit(f"{ckpt} belongs to another run")
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            ep0 = st["epoch"]
            t0 -= st["seconds"]
            print(f"  resumed after epoch {ep0} ({st['seconds']:.0f}s so "
                  f"far)", flush=True)
        for ep in range(ep0, a.epochs):
            g = torch.Generator().manual_seed(a.seed * 1000 + ep)
            order = torch.randperm(n, generator=g)
            tot = torch.zeros((), device=dev)
            for st in range(0, n, B):
                idx = order[st:st + B]
                if on_dev:
                    idx = idx.to(dev)
                xb = X[idx].to(dev, non_blocking=True)
                yb = Y[idx].to(dev, non_blocking=True)
                im = (xb.float() / 255 - 0.5).mul_(2).unsqueeze(1)
                cls = yb.long()
                with torch.autocast(device_type=dev.type,
                                    dtype=torch.bfloat16,
                                    enabled=a.amp and dev.type != "cpu"):
                    out = model(im)
                loss = ce(out.float(), cls)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if a.clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step()
                tot += loss.detach() * len(idx)
            sched.step()
            print(f"  epoch {ep + 1}/{a.epochs} loss "
                  f"{tot.item() / n:.4f} ({_time.time() - t0:.0f}s)",
                  flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": ep + 1,
                        "n": n, "epochs": a.epochs, "labels": LABELS,
                        "seconds": _time.time() - t0}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
        model.to("cpu")
        torch.save({"state": model.state_dict(), "classes": classes(),
                    "ch": a.ch, "depth": a.depth, "norm": a.norm,
                    "lr": a.lr, "variants": variants,
                    "rot_aug": a.rot_aug, "thicken": a.thicken,
                    "crops": len(imgs_u8), "epochs": a.epochs,
                    "batch": a.batch,
                    "labels": {"v5": "cls5", "v6": "cls6"}.get(LABELS,
                                                               "cls4"),
                    "val_movements": val_mvts}, model_path)

        if a.no_eval:
            print(f"model -> {model_path}")
            return

    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    if len(ck.get("classes", PIX_CLASSES)) in (len(PIX_CLASSES_V5),
                                               len(PIX_CLASSES_V6)):
        set_labels("v5" if len(ck["classes"]) == len(PIX_CLASSES_V5)
                   else "v6")
        if "boxes5" not in (recs[0] if recs else {"boxes5": 0}):
            recs = load_index(a.synth)
            if a.limit:
                recs = recs[:a.limit]
            train_recs, val_recs, val_mvts = split_by_movement(recs)
    model = UNet(cout=len(classes()), ch=ck.get("ch", 16),
                 depth=ck.get("depth", 3), norm=ck.get("norm", False))
    n_par = sum(p.numel() for p in model.parameters())
    model.load_state_dict(ck["state"])

    # ---- validation on unseen MOVEMENTS, 3 windows/page ------------------
    # stratified: each page kind gets its share of the eval budget
    kinds = {}
    for r in val_recs:
        kinds.setdefault("/rnd" in r["id"] and "random"
                         or ("-sys" in r["id"] and "system" or "short"),
                         []).append(r)
    held = []
    for k_, rs in sorted(kinds.items()):
        held += random.Random(1).sample(
            rs, min(len(rs), max(1, a.eval_pages // len(kinds))))
    head = ["# E11a detector report", "",
            f"UNet {n_par / 1e6:.3f} M params (ch={ck.get('ch', 16)}), "
            f"torch CPU. Classes: " + ", ".join(classes()) + ".", "",
            f"Trained on {', '.join(ck.get('variants', ALL_VARIANTS))} crops "
            f"of train-split pages (scale jitter {SCALE_JITTER}, rot-aug "
            f"±{ck.get('rot_aug', 0.0)}°). Validation: {len(held)} pages "
            f"of movements {val_mvts}, never seen in training (split by "
            "movement, so rep/aug variants of a bar cannot leak), 3 windows "
            "per page (left/middle/right). IoU per class.", ""]
    results = []
    for var in ALL_VARIANTS:
        acc = evaluate(model, eval_samples(held, var), var)
        results.append(acc)
        head += [f"## {acc['tag']}",
                 " ".join(f"{k}={v}" for k, v in acc["iou"].items()), ""]
    def subset(r):
        if "/rnd" in r["id"]:
            return "random"
        return "bwv-system" if "-sys" in r["id"] else "bwv-short"
    head += ["## clean variant by page kind", ""]
    for name in ("bwv-short", "bwv-system", "random"):
        sub = [r for r in held if subset(r) == name]
        if not sub:
            continue
        acc = evaluate(model, eval_samples(sub, "clean"), f"clean/{name}")
        acc["pages"] = len(sub)
        results.append(acc)
        head += [f"- {name} ({len(sub)} pages): "
                 + " ".join(f"{k}={v}" for k, v in acc["iou"].items())]
    head += [""]
    head += ["## rotation sweep (clean variant, page rotated by a fixed "
             "angle before cropping)", "",
             "| angle | " + " | ".join(classes()[1:]) + " |",
             "|---" * len(classes()) + "|"]
    for deg in ROT_SWEEP:
        acc = evaluate(model, eval_samples(held, "clean", rot=deg),
                       f"rot{deg:g}")
        acc["rot"] = deg
        results.append(acc)
        head.append(f"| {deg:g}° | " + " | ".join(
            str(acc["iou"].get(c, "–")) for c in classes()[1:]) + " |")
    with open(os.path.join(a.out, "detector_report.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(a.out, "detector_report.md"), "w") as f:
        f.write("\n".join(str(x) for x in head) + "\n")
    print(f"report -> {a.out}/detector_report.md")


if __name__ == "__main__":
    main()
