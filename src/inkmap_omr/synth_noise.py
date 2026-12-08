#!/usr/bin/env python3
"""E11a noise class: labels v6 = v5 + 'noise' (id 32), and the opt-in
per-pixel noise / low-confidence output of a v6 detector.

Idea (user, 2 Dec 2026): every pixel labelled -- music classes, paper, and
printing/copying artifacts as 'noise' -- so that ink which is neither music
nor known noise can be flagged (the "unexplained ink" ledger).

  crops   IN.pt OUT.pt   training crop file (labels v5, detector_train
          --save-crops) -> the same crops with artifacts drawn on a share of
          them and labels v6.  The crop count stays the same (the ~80k crop
          budget: replace, don't add).  Artifacts (apply_noise):
            speck      dust / paper specks, 1-7 px, grey to black
            stain      foxing and water stains: smooth blotches, rust spots
            show       show-through of the back page (another crop,
                       mirrored, faint and blurred)
            streak     scanner streaks: thin lines across the crop
            shadow     photo shadows: gutter/edge gradients, hand blobs
            border     dark page edge / scanner bed at one side
            smudge     ink blobs grown off a music stroke
            broken     short gaps in staff lines and stems (no ink, labels
                       unchanged: the line is still a line)
          Labels: a paper pixel becomes 'noise' where an artifact made it
          ink-dark (darker by >= 20 % of the paper level and below 60 % of
          the local paper level, a 41 px max filter: shadows and wide
          stains darken their surroundings too and stay paper; 1-bit
          crops: where it turned black after re-thresholding).
          Music under an artifact keeps its class.  On every crop, also the
          untouched ones, dark paper-labelled pixels more than 3 px from
          any music label (the specks of the 1-bit variants, stray ink of
          the thickening) become 'noise' (relabel_stray), so a dark pixel
          is never 'paper'.  Deterministic: crop i uses
          numpy default_rng([seed, i]).  --text P: a share P of the crops
          also get rendered lettering labelled 'text' (add_text: Hershey
          fonts incl. script, slant, hand wobble; capitals, lyrics,
          figured bass), drawn from its own stream (P = 0: crops as
          before) -- hand-lettered lyrics of the Westermann copy came out
          as noise without it.
  map     --model M PAGE... --out DIR   the opt-in noise output of a v6
          detector: per page noise.png (P(noise) x 255), conf.png (top class
          probability x 255), unknown.png (255 = ink the model does not
          explain: dark pixel whose top class is paper, or whose top
          probability is below --tau), cls.png (33-class argmax) and a
          JSON summary.  Pages are brought to the detector's staff-space
          scale first (staffspace.normalize, as every caller does); the
          scale is in the JSON.  Python: noise_maps(model, gray).

Usage:
  synth_noise.py crops IN.pt OUT.pt [--share 0.6] [--seed 32]
  synth_noise.py map --model unet_det_N_v11noise.pt PAGE.png ... --out DIR
                   [--tau 0.5] [--threads 4]
  synth_noise.py preview IN.pt OUT.png [--n 24]    (a contact sheet)
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

NOISE = 32
STRAY_DIST = 3            # px from any music label: farther dark = noise
KIND_P = {"speck": 0.55, "stain": 0.25, "show": 0.3, "streak": 0.2,
          "shadow": 0.15, "border": 0.08, "smudge": 0.15, "broken": 0.25}


def is_binary(img):
    """A 1-bit crop: (almost) no grey levels between black and white."""
    return np.count_nonzero((img > 8) & (img < 247)) < 0.002 * img.size


def paper_level(img):
    return 255.0 if is_binary(img) else max(64.0, float(np.percentile(img, 95)))


def music_mask(cls):
    return (cls > 0) & (cls != NOISE)


def far_from_music(cls, dist=STRAY_DIST):
    m = music_mask(cls)
    if not m.any():
        return np.ones(cls.shape, bool)
    d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    return d > dist


def relabel_stray(img, cls):
    """Dark paper-labelled pixels far from every music label -> noise
    (in place on cls; returns the number of pixels relabelled).  Grey
    crops: dark = below half the local paper level (41 px max filter), so
    the table around a photographed page stays paper."""
    g = img.astype(np.float32)
    if is_binary(img):
        dark = g < 128
    else:              # dark against the local paper (not a table or a
        bg = cv2.dilate(g, np.ones((41, 41), np.uint8))   # shadowed area)
        bg = np.minimum(cv2.GaussianBlur(bg, (0, 0), 8), paper_level(img))
        dark = g < 0.5 * bg
    dark &= cls == 0
    if not dark.any():
        return 0
    sel = dark & far_from_music(cls)
    cls[sel] = NOISE
    return int(sel.sum())


def _blob(layer, nr, cy, cx, r, val):
    ax = (max(1, int(round(r * nr.uniform(0.6, 1.4)))),
          max(1, int(round(r * nr.uniform(0.6, 1.4)))))
    cv2.ellipse(layer, (int(cx), int(cy)), ax, float(nr.uniform(0, 180)),
                0, 360, float(val), -1)


def _field(nr, h, w, sigma):
    f = cv2.GaussianBlur(nr.random((h, w)).astype(np.float32), (0, 0), sigma)
    f -= f.mean()
    return f / (f.std() + 1e-6)


def apply_noise(img, cls, nr, other=None, kinds=None):
    """Draw printing/copying artifacts on one grey crop (uint8, paper
    white) and label them.  other: another crop (uint8) for show-through.
    kinds: the artifact kinds to draw (default: each with KIND_P, at least
    one).  Returns (img, cls, kinds drawn)."""
    H, W = img.shape
    binary = is_binary(img)
    o = img.astype(np.float32)
    paper = paper_level(img)
    music = music_mask(cls)
    a = np.zeros((H, W), np.float32)            # darkening opacity 0..1
    erase = np.zeros((H, W), bool)
    if kinds is None:
        kinds = [k for k, p in KIND_P.items() if nr.random() < p]
        if not kinds:
            kinds = [list(KIND_P)[int(nr.integers(len(KIND_P)))]]
    done = []
    if "speck" in kinds:
        lay = np.zeros((H, W), np.float32)
        for _ in range(int(nr.integers(1, 40))):
            r = min(7.0, nr.lognormal(0.2, 0.6))
            _blob(lay, nr, nr.uniform(0, H), nr.uniform(0, W), r,
                  nr.uniform(0.45, 1.0))
        a = np.maximum(a, lay)
        done.append("speck")
    if "stain" in kinds:
        f = _field(nr, H, W, nr.uniform(6, 30))
        reg = np.clip((f - nr.uniform(0.6, 1.6)) * nr.uniform(0.5, 2.0), 0, 1)
        a = np.maximum(a, reg * nr.uniform(0.15, 0.65))
        lay = np.zeros((H, W), np.float32)
        for _ in range(int(nr.integers(0, 8))):         # rust spots
            _blob(lay, nr, nr.uniform(0, H), nr.uniform(0, W),
                  nr.uniform(1.5, 7), nr.uniform(0.3, 0.85))
        a = np.maximum(a, cv2.GaussianBlur(lay, (0, 0), nr.uniform(0.6, 2.0)))
        done.append("stain")
    if "show" in kinds and other is not None:
        ink = (255.0 - other.astype(np.float32)) / 255.0
        ink = ink[:, ::-1]
        if nr.random() < 0.3:
            ink = ink[::-1]
        ink = np.roll(ink, (int(nr.integers(-40, 40)), int(nr.integers(-40, 40))),
                      (0, 1))
        ink = cv2.GaussianBlur(np.ascontiguousarray(ink), (0, 0),
                               nr.uniform(0.5, 2.0))
        a = np.maximum(a, ink * nr.uniform(0.1, 0.6))
        done.append("show")
    if "streak" in kinds:
        for _ in range(int(nr.integers(1, 4))):
            vert = nr.random() < 0.8
            L = H if vert else W
            p = int(nr.integers(0, W if vert else H))
            wd = int(nr.integers(1, 4))
            prof = nr.uniform(0.3, 1.0) * (0.6 + 0.4 * np.clip(
                cv2.GaussianBlur(nr.random((L, 1)).astype(np.float32),
                                 (0, 0), 20)[:, 0] * 4 - 1.5, 0, 1))
            if nr.random() < 0.3:                       # dashed
                prof = prof * (cv2.GaussianBlur(nr.random((L, 1)).astype(
                    np.float32), (0, 0), 4)[:, 0] > 0.5)
            if vert:
                a[:, p:p + wd] = np.maximum(a[:, p:p + wd], prof[:, None])
            else:
                a[p:p + wd, :] = np.maximum(a[p:p + wd, :], prof[None, :])
        done.append("streak")
    if "shadow" in kinds:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        if nr.random() < 0.6:                           # edge / gutter
            side = int(nr.integers(4))
            d = (xx, W - 1 - xx, yy, H - 1 - yy)[side]
            d = d + nr.uniform(-60, 120)
            s = nr.uniform(0.4, 0.85) * np.exp(-np.clip(d, 0, None)
                                               / nr.uniform(10, 120))
        else:                                           # hand / object
            cy, cx = nr.uniform(-H / 2, 1.5 * H), nr.uniform(-W / 2, 1.5 * W)
            r = nr.uniform(0.2, 0.8) * max(H, W)
            s = nr.uniform(0.3, 0.75) * np.clip(
                1.5 - np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / r, 0, 1)
        a = 1 - (1 - a) * (1 - np.clip(s, 0, 1))
        done.append("shadow")
    if "border" in kinds:
        bw = int(nr.integers(4, 40))
        for side in nr.permutation(4):
            band = (np.s_[:, :bw], np.s_[:, W - bw:], np.s_[:bw, :],
                    np.s_[H - bw:, :])[side]
            if music[band].mean() < 0.002:
                L = H if side < 2 else W
                edge = bw * (0.5 + 0.5 * np.clip(cv2.GaussianBlur(
                    nr.random((L, 1)).astype(np.float32), (0, 0), 6)[:, 0]
                    * 3 - 1, 0, 1))
                yy, xx = np.mgrid[0:H, 0:W]
                d = (xx, W - 1 - xx, yy, H - 1 - yy)[side]
                e = edge[:, None] if side < 2 else edge[None, :]
                m = d < e
                a[m] = np.maximum(a[m], nr.uniform(0.8, 1.0))
                done.append("border")
                break
    if "smudge" in kinds and music.any():
        edge = music & ~cv2.erode(music.astype(np.uint8), np.ones((3, 3),
                                                              np.uint8)).astype(bool)
        ys, xs = np.nonzero(edge)
        if len(ys):
            lay = np.zeros((H, W), np.float32)
            for _ in range(int(nr.integers(1, 7))):
                j = int(nr.integers(len(ys)))
                _blob(lay, nr, ys[j] + nr.uniform(-2, 2), xs[j] + nr.uniform(-2, 2),
                      nr.uniform(1.5, 4.0), nr.uniform(0.8, 1.0))
            a = np.maximum(a, lay)
            done.append("smudge")
    if "broken" in kinds:
        lines = (cls == 1) | (cls == 17) | (cls == 3)
        ys, xs = np.nonzero(lines)
        if len(ys):
            for _ in range(int(nr.integers(2, 25))):
                j = int(nr.integers(len(ys)))
                horiz = cls[ys[j], xs[j]] != 3
                g = int(nr.integers(2, 6))
                if horiz:
                    sl = np.s_[max(0, ys[j] - 3):ys[j] + 4, xs[j]:xs[j] + g]
                else:
                    sl = np.s_[ys[j]:ys[j] + g, max(0, xs[j] - 3):xs[j] + 4]
                erase[sl] |= lines[sl]
            done.append("broken")
    if not binary and a.any():
        a = cv2.GaussianBlur(a, (0, 0), 0.5)
    new = o * (1 - np.clip(a, 0, 1))
    new[erase] = paper
    if binary:
        t = nr.uniform(110, 150)
        ink0 = (o < 128) & ~erase
        new = np.where(ink0 | (new < t), 0.0, 255.0)
    out = np.clip(np.round(new), 0, 255).astype(np.uint8)
    cls2 = cls.copy()
    if binary:
        lab = (out == 0) & (o >= 128)
    else:
        # ink-dark against the local paper: a shadow or a wide stain
        # darkens the paper around it too (illumination, not ink)
        bg = cv2.dilate(new.astype(np.float32), np.ones((41, 41), np.uint8))
        bg = np.minimum(cv2.GaussianBlur(bg, (0, 0), 8), paper)
        lab = ((o - new) >= 0.2 * paper) & (new < 0.6 * bg)
    cls2[(cls == 0) & lab] = NOISE
    return out, cls2, done


TEXT = 11
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
          cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
          cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
          cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX_SMALL)
_UP = "ABCDEFGHIJKLMNOPRSTUVW"
_LO = "abcdeghilmnorstuvz"


def _text_string(nr):
    """A lyric syllable run, a capitalised (hand-lettered) lyric, or a
    figured-bass / numeral group."""
    u = nr.random()
    if u < 0.35:                                   # LYRICS IN CAPITALS
        w = "".join(nr.choice(list(_UP), int(nr.integers(2, 5))))
        return w + ("-" if nr.random() < 0.4 else "")
    if u < 0.7:                                    # lyrics in lower case
        w = "".join(nr.choice(list(_LO), int(nr.integers(2, 5))))
        if nr.random() < 0.3:
            w = w[0].upper() + w[1:]
        return w + (" -" if nr.random() < 0.4 else ",." [int(nr.integers(2))]
                    if nr.random() < 0.2 else "")
    if u < 0.9:                                    # figured bass
        return "".join(nr.choice(list("#b765432"), int(nr.integers(1, 3))))
    return str(int(nr.integers(1, 40)))            # bar / rehearsal number


def add_text(img, cls, nr):
    """Render 1-4 strings (Hershey fonts incl. script, random weight,
    slant and a small elastic wobble: hand lettering, figured bass) on
    empty paper of one crop, labelled 'text' (11): unfamiliar lettering
    must stay text, not become noise.  Returns (img, cls, strings drawn)."""
    H, W = img.shape
    binary = is_binary(img)
    music = (cls > 0) & (cls != NOISE)
    busy = cv2.dilate(music.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ink = 0 if binary else int(np.percentile(img, 1))
    out, lab, n = img.copy(), cls.copy(), 0
    for _ in range(int(nr.integers(1, 5))):
        txt = _text_string(nr)
        font = int(nr.choice(_FONTS))
        cap = nr.uniform(10, 34)
        sc = cap / 22.0
        th = int(nr.integers(1, 4))
        (tw, tht), base = cv2.getTextSize(txt, font, sc, th)
        if tw + 8 >= W or tht + base + 8 >= H:
            continue
        m = np.zeros((tht + base + 8, tw + 8), np.uint8)
        cv2.putText(m, txt, (4, tht + 4), font, sc, 255, th, cv2.LINE_AA)
        hh, ww = m.shape
        sh = nr.uniform(-0.35, 0.35)                 # slant
        M = np.float32([[1, sh, -sh * hh / 2], [0, 1, 0]])
        m = cv2.warpAffine(m, M, (ww, hh))
        if nr.random() < 0.6:                        # hand wobble
            dx = cv2.GaussianBlur(nr.normal(0, 1, (hh, ww)).astype(np.float32), (0, 0), 3) * nr.uniform(4, 12)
            dy = cv2.GaussianBlur(nr.normal(0, 1, (hh, ww)).astype(np.float32), (0, 0), 3) * nr.uniform(4, 12)
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            m = cv2.remap(m, xx + dx, yy + dy, cv2.INTER_LINEAR)
        for _try in range(6):
            y0 = int(nr.integers(0, H - hh))
            x0 = int(nr.integers(0, W - ww))
            sel = m > 100
            if busy[y0:y0 + hh, x0:x0 + ww][sel].any():
                continue
            a = m.astype(np.float32) / 255
            win = out[y0:y0 + hh, x0:x0 + ww].astype(np.float32)
            new = win * (1 - a) + ink * a
            if binary:
                new = np.where(new < 128, 0, 255)
                sel = new == 0
            out[y0:y0 + hh, x0:x0 + ww] = np.clip(new, 0, 255).astype(np.uint8)
            lab[y0:y0 + hh, x0:x0 + ww][sel] = TEXT
            n += 1
            break
    return out, lab, n


def noisify(imgs, clss, share, seed, log_every=5000, text=0.0):
    """In place on uint8 tensors [n,256,256]; returns stats."""
    import torch
    n = len(imgs)
    stats = {"crops": n, "noised": 0, "stray_px": 0, "noise_px": 0,
             "kinds": {}}
    for i in range(n):
        nr = np.random.default_rng([seed, i])
        im = imgs[i].numpy()
        cl = clss[i].numpy()
        if text:          # own stream: text=0 leaves the crops as before
            tr = np.random.default_rng([seed, i, 11])
            if tr.random() < text:
                im, cl, nt = add_text(im, cl, tr)
                stats["text_crops"] = stats.get("text_crops", 0) + 1
                stats["text_strings"] = stats.get("text_strings", 0) + nt
        if nr.random() < share:
            j = (i * 7919 + 13) % n
            other = imgs[j].numpy() if j != i else None
            im2, cl2, kinds = apply_noise(im, cl, nr, other)
            stats["noised"] += 1
            for k in kinds:
                stats["kinds"][k] = stats["kinds"].get(k, 0) + 1
        else:
            im2, cl2 = im, cl.copy()
        stats["stray_px"] += relabel_stray(im2, cl2)
        stats["noise_px"] += int((cl2 == NOISE).sum())
        imgs[i] = torch.from_numpy(np.ascontiguousarray(im2))
        clss[i] = torch.from_numpy(np.ascontiguousarray(cl2))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{n}", flush=True)
    stats["noise_px_share"] = stats["noise_px"] / float(n * imgs[0].numel())
    return stats


def cmd_crops(a):
    import torch
    from .detector_train import PIX_CLASSES_V6
    b = torch.load(a.inp, weights_only=False)
    if b.get("labels", "v4") != "v5":
        sys.exit(f"{a.inp}: labels {b.get('labels')}, need v5")
    st = noisify(b["img"], b["cls"], a.share, a.seed, text=a.text)
    b["labels"] = "v6"
    b["classes"] = PIX_CLASSES_V6
    b["desc"] = (b.get("desc", "") + f"; synth_noise crops share {a.share} "
                 f"seed {a.seed} text {a.text} from {os.path.basename(a.inp)}")
    b["noise"] = st
    torch.save(b, a.out)
    print(json.dumps(st))
    print(f"saved -> {a.out}")


def cmd_preview(a):
    import torch
    b = torch.load(a.inp, weights_only=False, mmap=True)
    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(len(b["img"]), a.n, replace=False))
    tiles = []
    for i in idx:
        im = b["img"][i].numpy()
        cl = b["cls"][i].numpy()
        rgb = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        ov = rgb.copy()
        ov[cl == NOISE] = (0, 0, 255)
        ov[music_mask(cl) & (im < 128)] = (rgb[music_mask(cl) & (im < 128)]
                                           * 0.5 + np.array([120, 60, 0]))
        tiles.append(np.hstack([rgb, ov]))
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles) - 2, 3)]
    cv2.imwrite(a.out, np.vstack(rows))
    print(a.out)


def noise_maps(model, gray, tau=0.5):
    """A v6 detector (load_model(path, fine="v6")) on one page at detector
    scale -> dict of uint8 maps: noise (P(noise) x 255), conf (top class
    probability x 255), cls (argmax, 33 classes), unknown (255 where a dark
    pixel is explained by no class: top class paper, or top probability
    below tau)."""
    import torch
    from .detector import predict_logits
    lg = predict_logits(model, gray)
    if lg.shape[0] != NOISE + 1:
        raise ValueError(f"{lg.shape[0]} classes: not a labels-v6 model")
    p = torch.softmax(lg.float(), 0)
    conf, cls = p.max(0)
    g = gray.astype(np.float32)
    dark = g < 0.5 * max(64.0, float(np.percentile(g, 95)))
    unk = dark & ((cls.numpy() == 0) | (conf.numpy() < tau))
    return {"noise": (p[NOISE] * 255).round().byte().numpy(),
            "conf": (conf * 255).round().byte().numpy(),
            "cls": cls.byte().numpy(),
            "unknown": (unk * 255).astype(np.uint8),
            "dark_px": int(dark.sum())}


def cmd_map(a):
    import torch
    torch.set_num_threads(a.threads)
    from .detector import load_model
    from . import staffspace
    model = load_model(a.model, fine="v6")
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for path in a.pages:
        g0 = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if g0 is None:
            print(f"unreadable {path}")
            continue
        g, scale = (g0, 1.0) if a.no_normalize else staffspace.normalize(g0)
        m = noise_maps(model, g, a.tau)
        base = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0])
        for k in ("noise", "conf", "cls", "unknown"):
            cv2.imwrite(f"{base}.{k}.png", m[k])
        cl = m["cls"]
        row = {"page": path, "scale": scale, "shape": list(g.shape),
               "dark_px": m["dark_px"],
               "noise_px": int((cl == NOISE).sum()),
               "unknown_px": int((m["unknown"] > 0).sum()),
               "tau": a.tau}
        summ.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, "noise_maps.json"), "w") as f:
        json.dump(summ, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("crops")
    s.add_argument("inp")
    s.add_argument("out")
    s.add_argument("--share", type=float, default=0.6)
    s.add_argument("--seed", type=int, default=32)
    s.add_argument("--text", type=float, default=0.0,
                   help="share of crops that get rendered lettering (add_text)")
    s = sub.add_parser("preview")
    s.add_argument("inp")
    s.add_argument("out")
    s.add_argument("--n", type=int, default=24)
    s = sub.add_parser("map")
    s.add_argument("pages", nargs="+")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--tau", type=float, default=0.5)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--no-normalize", action="store_true")
    a = ap.parse_args()
    {"crops": cmd_crops, "preview": cmd_preview, "map": cmd_map}[a.cmd](a)


if __name__ == "__main__":
    main()
