#!/usr/bin/env python3
"""The detector on page images: which symbol every ink pixel belongs to.

Usage: detect.py [--model PATH] [--out DIR] [--overlay] [--v4] [--threads N] IMAGE...

Writes for every IMAGE (grey or colour, any resolution; the page is rescaled to the
detector's staff space and the maps are mapped back to the image's own size):

  NAME.cls.png      one byte per pixel: the class id (0 = paper)
  NAME.conf.png     one byte per pixel: the probability of that class, 0-255
  NAME.overlay.jpg  with --overlay: the page with every class in its own colour
  classes.json      the class names by id, the model and its sha256

The default model is the general detector (unet_det_N_v9gen2, 32 classes: staff and
ledger lines, filled and hollow heads, stems, beams, flags, rests, dots, clefs by kind,
key and bar accidentals by kind, time signatures, bar lines by kind, slurs, ties,
dynamics, text, ...).  --v4 gives the 17 coarse classes.  A low confidence is the
detector's own doubt: the checker turns it into review flags.

Deterministic on one CPU family.
"""
import argparse
import hashlib
import json
import os
import sys

from . import paths


def default_model():
    onnx = paths.model("synth", "model", "unet_det_N_v9gen2.onnx")
    return onnx if os.path.exists(onnx) else paths.model("synth", "model",
                                                         "unet_det_N_v9gen2.pt")


def palette(n):
    """n colours (BGR), fixed: hues spread by the golden ratio; class 0 has none."""
    import colorsys
    out = [(255, 255, 255)]
    for k in range(1, n):
        r, g, b = colorsys.hsv_to_rgb((k * 0.61803398875) % 1.0, 0.85, 0.5 + 0.4 * (k % 2))
        out.append((int(b * 255), int(g * 255), int(r * 255)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=None, help="checkpoint (.pt), ONNX export or a "
                    "comma list (ensemble); default the general detector")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--v4", action="store_true", help="the 17 coarse classes")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    import cv2
    import numpy as np
    import torch
    from .detector import load_model, predict
    from .detector_train import PIX_CLASSES, PIX_CLASSES_V5
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    path = a.model or default_model()
    path = paths.models(path)
    model = load_model(path, fine=not a.v4)
    names = PIX_CLASSES if a.v4 else PIX_CLASSES_V5
    os.makedirs(a.out, exist_ok=True)
    sha = []
    for p in path.split(","):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha.append(h.hexdigest())
    with open(os.path.join(a.out, "classes.json"), "w") as f:
        json.dump({"model": [os.path.basename(p) for p in path.split(",")],
                   "model_sha256": sha, "classes": names}, f, indent=1)
        f.write("\n")
    pal = np.array(palette(len(names)), np.float32)
    rc = 0
    for img in a.images:
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{img}: unreadable", file=sys.stderr)
            rc = 1
            continue
        cls, conf = predict(model, gray, norm=True, conf=True)
        stem = os.path.join(a.out, os.path.splitext(os.path.basename(img))[0])
        cv2.imwrite(stem + ".cls.png", cls)
        cv2.imwrite(stem + ".conf.png", conf)
        if a.overlay:
            ink = (255 - gray.astype(np.float32))[..., None] / 255
            col = pal[cls]
            over = 255 - ink * (255 - col) * (cls[..., None] > 0) \
                - ink * 255 * (cls[..., None] == 0)
            cv2.imwrite(stem + ".overlay.jpg", np.clip(over, 0, 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        ids, counts = np.unique(cls[gray < 128], return_counts=True)
        top = sorted(zip(counts.tolist(), ids.tolist()), reverse=True)[:6]
        print(f"{img}: " + ", ".join(f"{names[i]} {c}" for c, i in top))
    return rc


if __name__ == "__main__":
    sys.exit(main())
