#!/usr/bin/env python3
"""Staff-space estimation and scale normalization for detector input.

The detector is trained on renders with a staff space of ~20 px (STAFF_SIZE
29 at 200 dpi, scale jitter 0.6-1.4).  Real scans arrive at any resolution;
`normalize()` rescales a page so its staff space matches the training scale.

Estimator (classic OMR run-length method): in the binarized image, the most
frequent vertical BLACK run length is the staff-line thickness, the most
frequent vertical WHITE run length is the gap between lines; staff space =
thickness + gap.  Robust on anything with at least a few staff lines.

Usage as a script: staffspace.py IMAGE...  (prints the estimate per image)
"""
import sys

import cv2
import numpy as np

TRAIN_SPACE = 20.0     # px; measured median of the clean training renders


def _runs(col_bin):
    """Lengths of black and white vertical runs over all columns."""
    b = col_bin.astype(np.int8)
    # transitions along axis 0, padded so every run is closed
    pad = np.pad(b, ((1, 1), (0, 0)), constant_values=-1)
    blacks, whites = [], []
    for x in range(b.shape[1]):
        c = pad[:, x]
        edges = np.flatnonzero(c[1:] != c[:-1])
        if len(edges) < 2:
            continue
        lens = np.diff(edges)
        vals = c[edges[:-1] + 1]
        blacks.append(lens[vals == 1])
        whites.append(lens[vals == 0])
    cat = lambda a: np.concatenate(a) if a else np.zeros(0, int)
    return cat(blacks), cat(whites)


def estimate(gray, step=None):
    """(staff_space, line_thickness) in px, or (None, None) if no staff."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    _t, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    step = step or max(1, w // 400)            # ~400 columns are plenty
    blacks, whites = _runs(bw[:, ::step])
    if len(blacks) < 20 or len(whites) < 20:
        return None, None
    lim = max(4, h // 4)
    hb = np.bincount(blacks[blacks < lim])
    t = int(hb.argmax())
    # gap: ignore runs shorter than the line thickness (antialias noise)
    ws = whites[(whites > t) & (whites < lim)]
    if len(ws) < 20:
        return None, None
    hw = np.bincount(ws)
    # smooth (gaps vary ±1 px across a page) before taking the mode
    hw = np.convolve(hw, [1, 2, 1], mode="same")
    d = int(hw.argmax())
    return float(t + d), float(t)


def normalize(gray, lo=13.0, hi=27.0, target=TRAIN_SPACE):
    """Rescale gray to a staff space of `target` px when its estimate lies
    outside [lo, hi].  Returns (image, factor); factor 1.0 when the estimate
    fails or the page is in range.  Measured on held-out synthetic pages
    (detector.py): pages inside the training jitter range (12-28 px)
    lose accuracy when resampled (14 -> 20 px: slur F1 0.95 -> 0.80); pages
    outside it recover fully only when resampled to the CENTRE (32 -> 20 px:
    script 0.95, but 32 -> 26 px: 0.83; 10 -> 20 px: noteheads, accidentals,
    rests, dots back to >= 0.98)."""
    sp, _t = estimate(gray)
    if not sp or lo <= sp <= hi:
        return gray, 1.0
    f = target / sp
    h, w = gray.shape[:2]
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, (max(8, round(w * f)), max(8, round(h * f))),
                      interpolation=interp), f


if __name__ == "__main__":
    for p in sys.argv[1:]:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        sp, t = estimate(im) if im is not None else (None, None)
        print(f"{p}: space={sp} thickness={t}"
              + (f" shape={im.shape}" if im is not None else ""))
