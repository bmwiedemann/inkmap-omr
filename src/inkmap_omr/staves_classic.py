#!/usr/bin/env python3
"""Detect 5-line staves on a page image (classical method).

1. binarize, morphological opening with a horizontal kernel keeps only
   long horizontal strokes (staff lines, beams are short/thick and mostly
   vanish, ledger lines are short)
2. row profile inside narrow vertical strips (skew has little effect there)
3. peaks -> lines, 5 equidistant lines -> staff

Usage: staves_classic.py IMAGE [IMAGE...]
Writes IMAGE minus .png plus .staves.json:
  [[cx, cy, width, height, True], ...]  (pixels, sorted top->bottom)
"""
import json
import sys

import cv2
import numpy as np


def lines_in_strip(opened, x0, x1):
    prof = opened[:, x0:x1].mean(axis=1) / 255.0
    rows = np.where(prof > 0.35)[0]
    lines = []
    for y in rows:
        if lines and y - lines[-1][1] <= 2:
            lines[-1][1] = y
        else:
            lines.append([y, y])
    return [(a + b) / 2 for a, b in lines]


def group(centers):
    staves = []
    i = 0
    while i + 4 < len(centers):
        g = centers[i:i + 5]
        d = np.diff(g)
        if d.min() > 8 and d.max() < 80 and d.max() / d.min() < 1.4:
            staves.append(g)
            i += 5
            continue
        # a slur or tie running along a staff line adds a stray row a few px off
        # it (NBA-mode Nr. 1 p. 19 timpani, 5 Dec 2026): six rows, one dropped,
        # that make a strictly regular staff
        if i + 5 < len(centers):
            six = centers[i:i + 6]
            for k in range(6):
                g = six[:k] + six[k + 1:]
                d = np.diff(g)
                if d.min() > 8 and d.max() < 80 and d.max() / d.min() < 1.2:
                    staves.append(g)
                    i += 6
                    break
            else:
                i += 1
        else:
            i += 1
    return staves


def find_staves(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    bw = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 51, 15)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 40), 1))
    opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kern)
    # union over strips: a staff counts if found in any strip; staves
    # found in several strips are merged by their centre
    found = []
    sw = max(150, w // 16)
    for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        x0 = int(w * a)
        found += group(lines_in_strip(opened, x0, x0 + sw))
    found.sort(key=lambda g: g[2])
    best = []
    for g in found:
        if best and abs(g[2] - best[-1][-1][2]) < (g[4] - g[0]) * 0.6:
            best[-1].append(g)
        else:
            best.append([g])
    # drop weak clusters overlapping a stronger neighbour (false staves
    # made of beams/slurs or a staff detected with a line offset)
    changed = True
    while changed:
        changed = False
        for i in range(len(best) - 1):
            a, b = best[i], best[i + 1]
            ha = a[0][4] - a[0][0]
            if b[0][2] - a[0][2] < 1.5 * ha:
                del best[i if len(a) < len(b) else i + 1]
                changed = True
                break
    # use the median line positions of each cluster
    best = [list(np.median(np.array(c), axis=0)) for c in best]
    out = []
    for g in best:
        top, bot = int(g[0]), int(g[-1])
        band = opened[max(0, top - 2):bot + 3]
        xs = np.where(band.max(axis=0) > 0)[0]
        # robust extent: columns where at least 3 of 5 lines are present
        # +-6 rows per line tolerate skew of scanned pages
        cnt = sum((opened[max(0, int(y) - 6):int(y) + 7].max(axis=0) > 0)
                  .astype(int) for y in g)
        xs = np.where(cnt >= 3)[0]
        left, right = (int(xs.min()), int(xs.max())) if len(xs) else (0, w - 1)
        out.append([(left + right) / 2, (top + bot) / 2, right - left,
                    bot - top, True])
    return out


def find_systems(path, staves):
    """Group staves into systems: two neighbouring staves belong to the
    same system if some column bridges the gap between them with an
    (almost) continuous dark line -- the system barline at the start of
    every system, or barlines of bracketed groups.  Nothing bridges the
    gap between two systems.  Returns list of lists of staff indices."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    dark = (img < 128).astype(np.uint8)
    # tolerate 1-2 px jitter of a scanned line
    dark = cv2.dilate(dark, np.ones((1, 3), np.uint8))
    groups = [[0]] if staves else []
    for i in range(len(staves) - 1):
        a, b = staves[i], staves[i + 1]
        y0 = int(a[1] + a[3] / 2) + 3
        y1 = int(b[1] - b[3] / 2) - 3
        best = dark[y0:y1].mean(axis=0).max() if y1 > y0 else 1.0
        if best > 0.95:
            groups[-1].append(i + 1)
        else:
            groups.append([i + 1])
    return groups


if __name__ == "__main__":
    for p in sys.argv[1:]:
        st = find_staves(p)
        json.dump(st, open(p[:-4] + ".staves.json", "w"))
        sy = find_systems(p, st)
        json.dump(sy, open(p[:-4] + ".systems.json", "w"))
        print(p, len(st), [len(g) for g in sy])
