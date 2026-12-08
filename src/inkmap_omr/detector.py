#!/usr/bin/env python3
"""E11a symbol-level evaluation of the UNet detector on held-out movements.

Pixel IoU punishes 1-px boundary disagreement on thin glyphs (and the color
labels themselves wobble ±1 px from antialiasing), so it understates what a
downstream reader gets.  This script scores what matters:

* glyph classes (notehead, accidental, rest, dot, script, breathe, dynamic,
  structure, text): per-SYMBOL precision / recall / F1.  A truth symbol is
  a connected component of that class in the label map; it is found when
  the prediction covers >= COVER of its pixels with the same class.  A
  predicted component (area >= min area) is correct when >= COVER of its
  pixels lie within TOL px of truth of the same class.
* line classes (staff, stem/beam, slur): boundary-tolerant pixel P/R/F1 —
  a pixel counts as matched when the other side has the class within TOL px.

Inference runs on the WHOLE page (overlapping tiles, logits averaged), the
way the detector will be used, not on 256 px crops.

Scale test: clean pages resampled by fixed factors, scored with and without
staffspace.normalize() before inference (prediction mapped back to the
original page size before scoring).

Usage: detector.py [--model PATH] [--pages N] [--out DIR]
"""
import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from .detector_train import (UNet, PIX_CLASSES, WORK, load_index,  # noqa
                                split_by_movement, make_page,
                                PIX_CLASSES_V5, V5_TO_V4, set_labels,
                                PIX_CLASSES_V6, V6_TO_V4, V6_TO_V5)
from . import staffspace  # noqa: E402

GLYPH = [2, 16, 4, 5, 6, 14, 7, 8, 9, 10, 11]
LINE = [1, 3, 13, 12, 15]
# labels v5 (--fine): the split classes scored one by one
GLYPH5 = GLYPH + [18, 19, 20, 21, 22, 23, 24, 25, 29, 30, 31]
LINE5 = LINE + [17, 26, 27, 28]
COVER = 0.4
TOL = 2
MIN_AREA = 6


# production detector: the L+M ensemble (26 Nov): L = historical-engraving
# pages, M = L + worn 1-bit crops; mean probabilities.  Heldout real scans:
# durations 0.980 (L 0.979, M 0.979), accidentals 0.965, checker P 0.91 /
# R 0.57; members' disagreement lowers the confidence (head_lowconf review
# flags).  A single checkpoint path works everywhere too.
DEFAULT_MODEL = ",".join(os.path.join(WORK, "synth", "model",
                                      f"unet_det_{m}.pt") for m in "LM")


# the same ensemble as ONNX (detector_onnx.py export of each checkpoint): onnxruntime
# gives byte-identical checker output (all 63 movements, the omr-service bench)
# in about two thirds of the CPU time (log 30 Nov).  The checker uses it when
# both files are there.
DEFAULT_MODEL_ONNX = ",".join(os.path.join(WORK, "synth", "model",
                                           f"unet_det_{m}.onnx") for m in "LM")


def checker_model():
    """DEFAULT_MODEL_ONNX if its files exist, else DEFAULT_MODEL."""
    if all(os.path.exists(p) for p in DEFAULT_MODEL_ONNX.split(",")):
        return DEFAULT_MODEL_ONNX
    return DEFAULT_MODEL


class Ensemble(torch.nn.Module):
    """Several detectors as one: the output is the log of the MEAN class
    probability, so argmax = the averaged vote and softmax = the averaged
    probability (members that disagree lower the confidence map that the
    checker's review flags use)."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.out = members[0].out          # out_channels for callers

    def forward(self, x):
        p = torch.stack([torch.softmax(m(x), 1) for m in self.members])
        return torch.log(p.mean(0).clamp_min(1e-8))


class OnDemand(torch.nn.Module):
    """The first member on every tile, the others only on tiles where the
    first is unsure: more than `k` pixels that are ink (input darker than
    gray 200), not background by its argmax, and below probability `tau`.
    Such tiles get the Ensemble output (log mean probability), the rest the
    first member's log probability; so argmax and softmax mean the same as
    for Ensemble.  Counts tiles in n_tiles / n_more.
    Model path:  ondemand:TAU:K[:C1+C2...]:A,B[,...]"""

    INK = (200 / 255 - 0.5) * 2                 # input scale of predict_logits

    def __init__(self, members, tau, k, classes=None):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.out = members[0].out
        self.tau, self.k = tau, k
        self.classes = None if classes is None else torch.tensor(classes)
        self.n_tiles = self.n_more = 0
        import atexit
        atexit.register(lambda: print(
            f"ondemand tau {tau} k {k}: second members on {self.n_more} of "
            f"{self.n_tiles} tiles", file=sys.stderr))

    def forward(self, x):
        lo = self.members[0](x)
        p0 = torch.softmax(lo, 1)
        pm, am = p0.max(1)
        cls = (am != 0) if self.classes is None else torch.isin(am, self.classes)
        unsure = (x[:, 0] < self.INK) & cls & (pm < self.tau)
        need = unsure.flatten(1).sum(1) > self.k
        self.n_tiles += x.shape[0]
        self.n_more += int(need.sum())
        if not need.any():
            return torch.log(p0.clamp_min(1e-8))
        out = torch.log(p0.clamp_min(1e-8))
        i = need.nonzero()[:, 0]
        xs = x[i]
        p = torch.stack([p0[i]] + [torch.softmax(m(xs), 1)
                                   for m in self.members[1:]])
        out[i] = torch.log(p.mean(0).clamp_min(1e-8))
        return out


class CollapseV4(torch.nn.Module):
    """A v5 detector (32 classes) seen through the 17 v4 classes: the
    probabilities of the split classes are summed back (ledger -> staff,
    clef / key signature / time signature / bar line kinds -> structure,
    accidental kinds -> accidental, the clef's 8 -> text).  Output: log
    probabilities, so argmax and softmax behave as for a v4 model and every
    v4 caller (checker, evals, Ensemble) works unchanged."""

    def __init__(self, model, idx=None, k=None, drop=None):
        super().__init__()
        self.model = model
        self.drop = drop     # a class whose probability is removed and the
                             # rest renormalised (v6 'dropnoise:' view)
        if idx is None:      # v5 or v6 (noise -> paper) by the model's width
            v6 = model.out.out_channels == len(PIX_CLASSES_V6)
            idx = V6_TO_V4 if v6 else V5_TO_V4
        self.k = k or len(PIX_CLASSES)
        self.register_buffer("idx", torch.tensor(idx))
        self.out = torch.nn.Conv2d(1, self.k, 1)  # out_channels

    def forward(self, x):
        p = torch.softmax(self.model(x).float(), 1)
        if self.drop is not None:
            p = p.clone()
            p[:, self.drop] = 0
            p = p / p.sum(1, keepdim=True).clamp_min(1e-8)
        o = torch.zeros(p.shape[0], self.k, *p.shape[2:],
                        dtype=p.dtype, device=p.device)
        o.index_add_(1, self.idx, p)
        return torch.log(o.clamp_min(1e-8))


def CollapseV5(model, drop=None):
    """A v6 detector (33 classes, + noise) seen through the 32 v5 classes:
    noise counts as paper (or, drop=NOISE, is renormalised away), so every v5 caller (reader maps, adapt, survey)
    gets what it knows.  The noise channel itself: load_model(fine="v6")."""
    return CollapseV4(model, V6_TO_V5, len(PIX_CLASSES_V5), drop)


class OrtUNet(torch.nn.Module):
    """A detector exported with detector_onnx.py (UNet._forward, fp32), run by
    onnxruntime on the CPU; behaves like the UNet it came from (same
    padding to a multiple of 16 with white, crop back).  Threads: torch's
    setting at load time (callers set it first), one inter-op thread."""

    PAD = 16                               # 2 ** (depth - 1), depth 5

    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = torch.get_num_threads()
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # no busy-waiting between tiles: the torch side (softmax, blending)
        # runs in between, spinning threads would only burn its cores
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(path, so,
                                         providers=["CPUExecutionProvider"])
        k = self.sess.get_outputs()[0].shape[1]
        if not isinstance(k, int) or k not in (len(PIX_CLASSES),
                                               len(PIX_CLASSES_V5),
                                               len(PIX_CLASSES_V6)):
            raise ValueError(f"{path}: {k} output classes")
        self.out = torch.nn.Conv2d(1, k, 1)              # out_channels

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.PAD, (-W) % self.PAD
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), value=1.0)
        y = self.sess.run(None, {"input": np.ascontiguousarray(
            x.numpy(), dtype=np.float32)})[0]
        return torch.from_numpy(y)[..., :H, :W]


def load_model(path, fine=False):
    """One checkpoint, or a comma list of checkpoints -> Ensemble.
    A labels-v5 checkpoint is returned collapsed to the v4 classes
    (CollapseV4) unless fine=True, which gives its own 32 classes
    (PIX_CLASSES_V5; all members of a list must then be v5).
    A labels-v6 checkpoint (33 classes: v5 + noise) is collapsed alike to
    the v4 view, or the 32 v5 classes for fine=True: the noise probability
    is removed and the rest renormalised, so a pixel the net calls noise
    keeps its best other class (noise -> paper lost augmentation dots on
    BGA: 29 vs 11 dotted-half disagreements, v11noise s9); a checkpoint
    with "noise_view": "paper" adds noise to paper instead.
    fine="v6" returns its own 33 classes (opt-in noise channel).
    A .onnx path (detector_onnx.py export of a checkpoint) runs in onnxruntime.
    "ondemand:TAU:K:A,B" runs B only where A is unsure (OnDemand)."""
    if path.startswith("ondemand:"):
        parts = path.split(":")
        tau, k, rest = parts[1], parts[2], parts[-1]
        classes = [int(c) for c in parts[3].split("+")] if len(parts) == 5 else None
        return OnDemand([load_model(p, fine) for p in rest.split(",") if p],
                        float(tau), int(k), classes).eval()
    if "," in path:
        return Ensemble([load_model(p, fine) for p in path.split(",")
                         if p]).eval()
    if path.endswith(".onnx"):
        m = OrtUNet(path).eval()
        if m.out.out_channels == len(PIX_CLASSES_V6):
            return _v6(m, fine)
        if fine == "v6":
            raise ValueError(f"{path} is not a labels-v6 model")
        if m.out.out_channels == len(PIX_CLASSES_V5):
            return m if fine else CollapseV4(m).eval()
        if fine:
            raise ValueError(f"{path} is not a labels-v5 model")
        return m
    ck = torch.load(path, map_location="cpu", weights_only=False)
    names = ck.get("classes", PIX_CLASSES)
    m = UNet(cout=len(names), ch=ck.get("ch", 16),
             depth=ck.get("depth", 3), norm=ck.get("norm", False))
    m.load_state_dict(ck["state"])
    m.eval()
    if len(names) == len(PIX_CLASSES_V6):
        return _v6(m, fine, ck.get("noise_view", "drop") == "drop")
    if fine == "v6":
        raise ValueError(f"{path} is not a labels-v6 model")
    if len(names) == len(PIX_CLASSES_V5):
        return m if fine else CollapseV4(m).eval()
    if fine:
        raise ValueError(f"{path} is not a labels-v5 model")
    return m


def _v6(m, fine, drop=True):
    if fine == "v6":
        return m
    d = len(PIX_CLASSES_V6) - 1 if drop else None
    return (CollapseV5(m, d) if fine else
            CollapseV4(m, V6_TO_V4, None, d)).eval()


@torch.no_grad()
def predict_logits(model, gray, tile=768, overlap=128):
    """Whole-page class logits (K, H, W): overlapping tiles, averaged with a
    tent weight so tile borders (least context) count least."""
    h, w = gray.shape
    x = torch.from_numpy((gray.astype(np.float32) / 255 - 0.5) * 2)
    if h <= tile and w <= tile:
        return model(x[None, None])[0]
    K = model.out.out_channels
    acc = torch.zeros(K, h, w)
    wsum = torch.zeros(1, h, w)
    st = tile - overlap
    ys = list(range(0, max(1, h - tile), st)) + [max(0, h - tile)]
    xs = list(range(0, max(1, w - tile), st)) + [max(0, w - tile)]
    ramp = lambda n: torch.minimum(torch.arange(n) + 1.0,
                                   torch.arange(n, 0, -1).float()).clamp(
                                       max=overlap / 2)
    for y0 in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            t = x[y0:y0 + tile, x0:x0 + tile]
            lo = model(t[None, None])[0]
            wt = ramp(t.shape[0])[:, None] * ramp(t.shape[1])[None, :]
            acc[:, y0:y0 + t.shape[0], x0:x0 + t.shape[1]] += lo * wt
            wsum[:, y0:y0 + t.shape[0], x0:x0 + t.shape[1]] += wt
    return acc / wsum


def predict(model, gray, norm=False, conf=False):
    """Class map at gray's own size; norm=True rescales to the training
    staff space first and maps the prediction back.  conf=True returns
    (class map, confidence map): the winning class's softmax probability
    per pixel, uint8 0-255 (the per-pixel uncertainty the checker turns
    into per-symbol review flags)."""
    f = 1.0
    g = gray
    if norm:
        g, f = staffspace.normalize(gray)
    lo = predict_logits(model, g)
    if f != 1.0:
        lo = F.interpolate(lo[None], size=gray.shape, mode="bilinear",
                           align_corners=False)[0]
    if conf:
        pm, am = torch.softmax(lo, 0).max(0)
        return am.numpy().astype(np.uint8), \
            (pm * 255).round().numpy().astype(np.uint8)
    return lo.argmax(0).numpy().astype(np.uint8)


class Score:
    def __init__(self, glyph=None, line=None, names=None):
        self.glyph = GLYPH if glyph is None else glyph
        self.line = LINE if line is None else line
        self.names = PIX_CLASSES if names is None else names
        self.g = {k: [0, 0, 0, 0] for k in self.glyph}  # tp_t n_t tp_p n_p
        self.l = {k: [0, 0, 0, 0] for k in self.line}
        self.miss_as = {}                           # class -> {pred: n}

    def add(self, pred, truth):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (2 * TOL + 1, 2 * TOL + 1))
        for k in self.glyph:
            t = (truth == k).astype(np.uint8)
            p = (pred == k).astype(np.uint8)
            a = self.g[k]
            n, lab, st, _ = cv2.connectedComponentsWithStats(t, 8)
            if n > 1:
                hit = np.bincount(lab.ravel(), weights=p.ravel(),
                                  minlength=n)[1:]
                area = st[1:, cv2.CC_STAT_AREA]
                ok = hit >= COVER * area
                a[0] += int(ok.sum())
                a[1] += n - 1
                for i in np.flatnonzero(~ok) + 1:
                    vals = pred[lab == i]
                    m = int(np.bincount(vals, minlength=len(self.names))
                            .argmax())
                    d = self.miss_as.setdefault(k, {})
                    d[m] = d.get(m, 0) + 1
            n, lab, st, _ = cv2.connectedComponentsWithStats(p, 8)
            if n > 1:
                td = cv2.dilate(t, ker)
                hit = np.bincount(lab.ravel(), weights=td.ravel(),
                                  minlength=n)[1:]
                area = st[1:, cv2.CC_STAT_AREA]
                keep = area >= MIN_AREA
                a[2] += int(((hit >= COVER * area) & keep).sum())
                a[3] += int(keep.sum())
        for k in self.line:
            t = (truth == k).astype(np.uint8)
            p = (pred == k).astype(np.uint8)
            a = self.l[k]
            a[0] += int((t & cv2.dilate(p, ker)).sum())
            a[1] += int(t.sum())
            a[2] += int((p & cv2.dilate(t, ker)).sum())
            a[3] += int(p.sum())

    def rows(self):
        out = {}
        for k, (tpt, nt, tpp, np_) in {**self.g, **self.l}.items():
            r = tpt / nt if nt else None
            pr = tpp / np_ if np_ else None
            f1 = 2 * r * pr / (r + pr) if r and pr else None
            out[self.names[k]] = {
                "P": None if pr is None else round(pr, 3),
                "R": None if r is None else round(r, 3),
                "F1": None if f1 is None else round(f1, 3),
                "n": nt}
        return out


def kind(r):
    if "/rnd" in r["id"]:
        return "random"
    return "system" if "-sys" in r["id"] else "short"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default=os.path.join(WORK, "synth"))
    ap.add_argument("--model", default=os.path.join(WORK, "synth", "model",
                                                    "unet_det.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--pages", type=int, default=60)
    ap.add_argument("--variants", default="clean,scan,photo,1bit")
    ap.add_argument("--scales", default="0.5,0.7,1.6")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fine", action="store_true",
                    help="labels-v5 model: score its 32 classes against the "
                         "v5 maps (report symbol_report_v5.*); default is "
                         "the v4 view, comparable with older models")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = a.out or os.path.dirname(a.model.split(",")[0])
    model = load_model(a.model, fine=a.fine)
    glyph, line, names = GLYPH, LINE, PIX_CLASSES
    if a.fine:
        set_labels("v5")
        glyph, line, names = GLYPH5, LINE5, PIX_CLASSES_V5
    recs = load_index(a.synth)
    _train, val, mvts = split_by_movement(recs)
    by = {}
    for r in val:
        by.setdefault(kind(r), []).append(r)
    held = []
    for k, rs in sorted(by.items()):
        held += random.Random(2).sample(rs, min(len(rs),
                                                a.pages // len(by)))
    print(f"{len(held)} held-out pages of movements {mvts}", flush=True)
    results = {}
    t0 = time.time()
    for var in a.variants.split(","):
        sc = Score(glyph, line, names)
        for r in held:
            pg = make_page(r, var, None)
            if pg is None:
                continue
            img, cls, _ = pg
            sc.add(predict(model, img), cls)
        results[var] = sc.rows()
        if var == "clean":
            results["clean_miss_as"] = {
                names[k]: {names[m]: n for m, n in
                           sorted(d.items(), key=lambda x: -x[1])}
                for k, d in sc.miss_as.items()}
        print(f"  {var} done ({time.time() - t0:.0f}s)", flush=True)
    for s in [float(x) for x in a.scales.split(",") if x]:
        for norm in (False, True):
            sc = Score(glyph, line, names)
            for r in held:
                pg = make_page(r, "clean", None)
                if pg is None:
                    continue
                img, cls, _ = pg
                h, w = img.shape
                nh, nw = round(h * s), round(w * s)
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA
                                 if s < 1 else cv2.INTER_CUBIC)
                cls = cv2.resize(cls, (nw, nh),
                                 interpolation=cv2.INTER_NEAREST)
                sc.add(predict(model, img, norm=norm), cls)
            tag = f"scale{s:g}" + ("+norm" if norm else "")
            results[tag] = sc.rows()
            print(f"  {tag} done ({time.time() - t0:.0f}s)", flush=True)

    cls_order = [names[k] for k in glyph + line]
    lines = ["# E11a symbol-level report", "",
             f"Model `{a.model}`; {len(held)} whole pages of held-out "
             f"movements {mvts} (stratified short/system/random). Glyph "
             f"classes: per-symbol P/R (connected components, >= "
             f"{COVER:.0%} coverage, {TOL} px tolerance, predicted "
             f"components < {MIN_AREA} px ignored). Line classes (staff, "
             f"stemb, slur): pixel P/R within {TOL} px. Cells: F1 (P/R).",
             "", "| setting | " + " | ".join(cls_order) + " |",
             "|---" * (len(cls_order) + 1) + "|"]
    for tag, rows in results.items():
        if tag.endswith("miss_as"):
            continue
        cells = []
        for c in cls_order:
            v = rows.get(c, {})
            cells.append("–" if v.get("F1") is None else
                         f"**{v['F1']:.3f}** ({v['P']:.2f}/{v['R']:.2f})")
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    lines += ["", "Truth symbol counts (clean): " + ", ".join(
        f"{c}={results['clean'][c]['n']}" for c in cls_order
        if c in results.get("clean", {})), "",
        "## missed clean symbols: majority predicted class", ""]
    for c, d in results.get("clean_miss_as", {}).items():
        lines.append(f"- {c}: " + ", ".join(f"{m} {n}"
                                            for m, n in list(d.items())[:4]))
    stem = "symbol_report_v5" if a.fine else "symbol_report"
    with open(os.path.join(out, stem + ".json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(out, stem + ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
