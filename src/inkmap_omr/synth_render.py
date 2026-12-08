"""LilyPond page -> image, for the synthetic page generators (synth_random.py,
synth_style.py)."""
import os
import re
import subprocess

import cv2
import numpy as np

STAFF_SIZE = 29          # ~20 px staff space at 200 dpi (homr scan scale)


def render(ly, tmpdir, idx, dpi):
    path = os.path.join(tmpdir, f"p{idx}")
    # single tall page: page-fitting nondeterminism ("2 or 3 pages") makes
    # multi-page stacking differ between renders, which misaligns the
    # pixel labels of the color pass; 40 cm fits every page kind
    import re as _re
    with open(path + ".ly", "w") as f:
        f.write(_re.sub(r"paper-height = \d+\\cm",
                        lambda _m: "paper-height = 40\\cm", ly))
    r = subprocess.run(["lilypond", "-o", path, path + ".ly"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(path + ".pdf"):
        return None, (r.stderr or "")[-300:]
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), path + ".pdf", path],
                   check=True, capture_output=True)
    def nat(s):
        m = re.search(r"-(\d+)\.png$", s)
        return int(m.group(1)) if m else 0
    pngs = sorted((p for p in os.listdir(tmpdir)
                   if p.startswith(f"p{idx}-") and p.endswith(".png")),
                  key=nat)
    if not pngs:
        return None, "no png"
    imgs = [cv2.imread(os.path.join(tmpdir, p)) for p in pngs]
    img = imgs[0] if len(imgs) == 1 else np.vstack(imgs)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(g < 250)
    if len(ys):
        img = img[max(0, ys.min() - 20):ys.max() + 20,
                  max(0, xs.min() - 20):xs.max() + 20]
    return img, path + ".ly"
