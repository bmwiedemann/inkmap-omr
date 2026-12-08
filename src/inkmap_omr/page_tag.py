#!/usr/bin/env python3
"""E11 image-type tag (opt-in experiment, TYPE-TAG, 1 Dec 2026).

One detector for every kind of input, told what kind of image it reads:

  born   born-digital (vector PDF rendered: perfectly straight lines)
  scan   clean grey scan
  1bit   1-bit scan of an old / noisy print
  photo  phone photo (rotation, curl, blur, uneven light)
  unknown  (no tag: the general behaviour)

The tag is one-hot, as constant planes concatenated to the input of every
encoder block of the UNet (TagUNet); "unknown" is all zeros.  A TagUNet made
from a plain checkpoint (the new weights zero) computes exactly what the
plain net computes, for every tag.  Training drops the tag to unknown on
--drop (20 %) of the crops, so a wrong or missing tag falls back to the
general behaviour.

Subcommands
  crops   regenerate a crop file of detector_train.py --save-crops with
          the same arguments and seed, record each crop's tag (how it was
          rendered) and check that the crops are byte-identical to the
          stored file; writes FILE.tags.pt (uint8 per crop, 255 = unknown)
  train   fine-tune a TagUNet from a plain or tagged checkpoint on crop
          files + their .tags.pt (the detector_train.py train loop:
          same class weights, optimiser, schedule, resume per epoch)
  auto    the deterministic auto-detector on sources (PDF, images) and
          page images; prints / writes the per-page and per-source tags
  run     run a script (an eval, reader_job.py, the checker) with tag
          models loadable by detector.load_model and the tag of each
          page set from E11_TAG: unknown | born | scan | 1bit | photo |
          auto | rules:FILE.json ([[regex on the image path, tag], ...],
          first match; no match = error).  E11_TAG_LOG=FILE appends one
          line per page (path, tag).

Nothing here changes a default: plain checkpoints load and run as before.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

TAGS = ("born", "scan", "1bit", "photo")
UNKNOWN = 255                       # in .tags.pt files; -1 in tensors
# rendering variant of detector_train -> tag ('general' is decided per
# crop from what apply_general drew, see _general_tag)
VARIANT_TAG = {"clean": "born", "scan": "scan", "photo": "photo",
               "1bit": "1bit", "1bitphoto": "1bit", "1bitworn": "1bit",
               "phone": "photo", "oldprint": "1bit", "reqprint": "1bit"}


def tag_index(t):
    """'born' ... 'photo' -> 0..3; 'unknown' / None -> -1."""
    if t is None or t == "unknown":
        return -1
    return TAGS.index(t)


# --------------------------------------------------------------------------
# model

def _nn():
    import torch
    import torch.nn as nn
    return torch, nn


def make_tag_unet(cout, ch=16, depth=5, norm=True, ntag=len(TAGS)):
    """A TagUNet (subclass of the UNet of detector_train as imported in
    this process)."""
    torch, nn = _nn()
    from .detector_train import UNet

    class TagUNet(UNet):
        """UNet with ntag constant one-hot planes at the input of every
        encoder block.  forward(x, tag=None): tag None -> self.tag (set by
        set_tag / set_page; None = unknown), an int, or a LongTensor [B]
        with -1 for unknown."""

        def __init__(self):
            super().__init__(cin=1, cout=cout, ch=ch, depth=depth, norm=norm)
            self.ntag = ntag
            for d in self.down:
                c = d[0]
                d[0] = nn.Conv2d(c.in_channels + ntag, c.out_channels, 3,
                                 padding=1, bias=c.bias is not None)
            self.tag = None
            self.tag_mode = "unknown"
            self.tag_rules = None
            self.tag_log = None

        # a plain UNet state: the tag weights start at zero
        def load_plain(self, sd):
            own = self.state_dict()
            out = {}
            for k, v in sd.items():
                k2 = (self._OLD.get(k.split(".")[0], k.split(".")[0])
                      + k[len(k.split(".")[0]):])
                if k2 in own and own[k2].shape != v.shape:
                    w = torch.zeros_like(own[k2])
                    w[:, :v.shape[1]] = v
                    v = w
                out[k2] = v
            nn.Module.load_state_dict(self, out, strict=True)

        def set_tag(self, t):
            self.tag = None if tag_index(t) < 0 else tag_index(t)

        def set_page(self, gray, path=None):
            """Tag of the page about to be predicted, from tag_mode."""
            m = self.tag_mode
            if m == "auto":
                t = page_tag(gray)["tag"]
            elif m == "rules":
                t = None
                for rx, tg in self.tag_rules:
                    if path and re.search(rx, path):
                        t = tg
                        break
                if t is None:
                    raise RuntimeError(f"E11_TAG rules: no rule for {path}")
            else:
                t = m
            self.set_tag(t)
            if self.tag_log:
                with open(self.tag_log, "a") as f:
                    f.write(f"{path}\t{t}\n")

        def _vec(self, tag, B, x):
            if tag is None:
                tag = self.tag
            if tag is None or isinstance(tag, int):
                v = torch.zeros(B, self.ntag, 1, 1, dtype=x.dtype,
                                device=x.device)
                if tag is not None and tag >= 0:
                    v[:, tag] = 1
                return v
            idx = tag.to(x.device).long()
            v = torch.zeros(B, self.ntag + 1, dtype=x.dtype, device=x.device)
            v[torch.arange(B, device=x.device),
              torch.where(idx < 0, self.ntag, idx)] = 1
            return v[:, :self.ntag, None, None]

        def forward(self, x, tag=None):
            m = 2 ** (self.depth - 1)
            H, W = x.shape[-2:]
            ph, pw = (-H) % m, (-W) % m
            if ph or pw:
                x = nn.functional.pad(x, (0, pw, 0, ph), value=1.0)
            t = self._vec(tag, x.shape[0], x)
            skips = []
            for i, d in enumerate(self.down):
                if i:
                    x = self.p(self.drop(x) if i == 1 else x)
                x = d(torch.cat([x, t.to(x.dtype).expand(
                    -1, -1, x.shape[-2], x.shape[-1])], dim=1))
                skips.append(x)
            for i in range(self.depth - 2, -1, -1):
                x = self.up[i](torch.cat([self.u(x), skips[i]], dim=1))
            return self.out(x)[..., :H, :W]

    return TagUNet()


def is_tag_checkpoint(ck):
    return isinstance(ck, dict) and "tags" in ck


def load_tag_model(path_or_ck):
    """TagUNet from a tagged checkpoint (eval mode, tag unknown)."""
    torch, _ = _nn()
    ck = path_or_ck if isinstance(path_or_ck, dict) else \
        torch.load(path_or_ck, map_location="cpu", weights_only=False)
    m = make_tag_unet(len(ck["classes"]), ck.get("ch", 16),
                      ck.get("depth", 5), ck.get("norm", True),
                      len(ck["tags"]))
    m.load_state_dict(ck["state"])
    return m.eval()


# --------------------------------------------------------------------------
# crops with tags

_FLAGS = {}


class _Cv2Spy:
    """Stands in for the cv2 module inside detector_train while
    apply_general runs: counts blur and JPEG calls."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, k):
        return getattr(self._real, k)

    def GaussianBlur(self, *a, **k):
        _FLAGS["blur"] = _FLAGS.get("blur", 0) + 1
        return self._real.GaussianBlur(*a, **k)

    def imencode(self, *a, **k):
        _FLAGS["jpeg"] = _FLAGS.get("jpeg", 0) + 1
        return self._real.imencode(*a, **k)


def _install_spies(T):
    """Wrap apply_general / apply_phone of module T to record the draw."""
    if getattr(T, "_tag_spied", False):
        return
    orig_gen, orig_phone, real_cv2 = T.apply_general, T.apply_phone, T.cv2
    spy = _Cv2Spy(real_cv2)

    def phone(*a, **k):
        _FLAGS["phone"] = 1
        T.cv2 = real_cv2              # phone's own blurs do not count
        try:
            return orig_phone(*a, **k)
        finally:
            T.cv2 = spy

    def general(img, cls, rng, page=None):
        _FLAGS.clear()
        T.cv2, T.apply_phone = spy, phone
        try:
            o, c = orig_gen(img, cls, rng, page=page)
        finally:
            T.cv2, T.apply_phone = real_cv2, orig_phone
        _FLAGS["tag"] = _general_tag(o)
        return o, c

    T.apply_general = general
    T._tag_spied = True


def _general_tag(o):
    """Nearest type of one 'general' crop: phone on top -> photo; only two
    grey levels (the 45 % binarised branch) -> 1bit; blurred or grain/JPEG
    -> scan; none of these (clean render with print-style changes) -> born."""
    if _FLAGS.get("phone"):
        return "photo"
    if np.isin(o, (0, 255)).all():
        return "1bit"
    if _FLAGS.get("blur") or _FLAGS.get("jpeg"):
        return "scan"
    return "born"


def _crop_worker_tagged(job):
    """detector_train._crop_worker, the same rng sequence, plus the tag
    of every crop."""
    import random
    import torch
    from . import detector_train as T
    _install_spies(T)
    labels, train_recs, variants, n, seed, rot_aug, thicken = job
    T.set_labels(labels)
    rng = random.Random(seed)
    rare_boxes = [(rec, b) for rec in train_recs
                  for b in rec.get("boxes", []) if b[0] in T.RARE]
    rare5 = {}
    if T.LABELS == "v5":
        for rec in train_recs:
            for b in rec.get("boxes5", []):
                rare5.setdefault(b[0], []).append((rec, b))
    kinds5 = sorted(rare5)
    page_w = [max(1.0, r["size"][1] / 1000) for r in train_recs]
    wts = [T.VARIANT_W.get(v, 0.1) for v in variants]
    imgs, clss, tags, vars_ = [], [], [], []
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
        _FLAGS.clear()
        s = T.make_pair(rec, var, rng, size=256, center=center,
                        rot_aug=rot_aug, thicken=thicken)
        if s is not None:
            imgs.append(((s[0][0] / 2 + 0.5) * 255).round().to(torch.uint8))
            clss.append(s[1].to(torch.uint8))
            t = _FLAGS.get("tag") if var == "general" else VARIANT_TAG[var]
            tags.append(TAGS.index(t))
            vars_.append(var)
    return imgs, clss, tags, vars_


def cmd_crops(a):
    """Regenerate a --save-crops file with its tags."""
    import torch
    from multiprocessing import Pool
    from . import detector_train as T
    T.set_labels(a.labels)
    recs = T.load_index(a.synth)
    train_recs, _, _ = T.split_by_movement(recs)
    variants = tuple(v for v in a.variants.split(",") if v)
    W = a.split_workers
    per = [a.crops // W + (i < a.crops % W) for i in range(W)]
    jobs = [(a.labels, train_recs, variants, k, a.seed * 7919 + i,
             a.rot_aug, a.thicken) for i, k in enumerate(per)]
    with Pool(a.procs) as pool:
        res = pool.map(_crop_worker_tagged, jobs)
    img = torch.stack([x for r in res for x in r[0]])
    cls = torch.stack([x for r in res for x in r[1]])
    tags = torch.tensor([x for r in res for x in r[2]], dtype=torch.uint8)
    vars_ = [x for r in res for x in r[3]]
    out = {"tags": tags, "tag_names": TAGS, "variants": vars_,
           "args": vars(a)}
    if a.compare:
        b = torch.load(a.compare, weights_only=False, mmap=True)
        same = (len(b["img"]) == len(img)
                and torch.equal(b["img"], img) and torch.equal(b["cls"], cls))
        out["identical_to"] = a.compare if same else None
        print(f"identical to {a.compare}: {same}")
        if not same and len(b["img"]) == len(img):
            d = (b["img"] != img).flatten(1).any(1)
            print(f"  crops that differ: {int(d.sum())} of {len(img)}")
    if a.save_crops:
        torch.save({"img": img, "cls": cls, "labels": a.labels,
                    "classes": T.classes(), "tags": tags,
                    "desc": f"page_tag crops {variants} seed {a.seed}"},
                   a.save_crops)
        print(f"saved -> {a.save_crops}")
    from collections import Counter
    print("tags:", dict(Counter(TAGS[t] for t in tags.tolist())))
    print("variants:", dict(Counter(vars_)))
    torch.save(out, a.out)
    print(f"tags -> {a.out}")


def cmd_subset(a):
    """Tags of FILE:N style subsets (the randperm(1234) of --load-crops)."""
    import torch
    t = torch.load(a.tags, weights_only=False)
    g = torch.Generator().manual_seed(1234)
    keep = torch.randperm(len(t["tags"]), generator=g)[:a.n]
    out = dict(t)
    out["tags"] = t["tags"][keep]
    out["variants"] = [t["variants"][i] for i in keep.tolist()]
    out["subset_of"] = (a.tags, a.n)
    if a.compare:
        b = torch.load(a.compare, weights_only=False, mmap=True)
        src = torch.load(a.full, weights_only=False, mmap=True)
        ok = torch.equal(b["img"], src["img"][keep]) and \
            torch.equal(b["cls"], src["cls"][keep])
        print(f"{a.compare} == {a.full}[randperm(1234)[:{a.n}]]: {ok}")
        if not ok:
            sys.exit(1)
    torch.save(out, a.out)
    print(f"tags -> {a.out}")


# --------------------------------------------------------------------------
# training

def cmd_train(a):
    import random
    import time
    import torch
    import torch.nn as nn
    from . import detector_train as T
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    imgs, clss, tags = [], [], []
    labels = None
    for spec, tspec in zip(a.load_crops.split(","), a.tags.split(",")):
        f, _, nkeep = spec.partition(":")
        b = torch.load(f, weights_only=False)
        tg = torch.load(tspec, weights_only=False)["tags"]
        if len(tg) != len(b["img"]):
            sys.exit(f"{tspec}: {len(tg)} tags for {len(b['img'])} crops")
        labels = labels or b.get("labels", "v4")
        if b.get("labels", "v4") != labels:
            sys.exit("crop files of different label versions")
        if nkeep and int(nkeep) < len(b["img"]):
            g = torch.Generator().manual_seed(1234)
            keep = torch.randperm(len(b["img"]), generator=g)[:int(nkeep)]
            b["img"], b["cls"], tg = b["img"][keep], b["cls"][keep], tg[keep]
        imgs.append(b["img"])
        clss.append(b["cls"])
        tags.append(tg)
        del b
    T.set_labels(labels)
    X8, Y8 = torch.cat(imgs), torch.cat(clss)
    TG = torch.cat(tags).long()
    TG[TG == UNKNOWN] = -1
    del imgs, clss
    n = len(X8)
    from collections import Counter
    print(f"{n} crops from {a.load_crops}; tags "
          f"{dict(Counter(TAGS[t] if t >= 0 else 'unknown' for t in TG.tolist()))}; "
          f"drop to unknown {a.drop}", flush=True)
    K = len(T.classes())
    ik = torch.load(a.init, map_location="cpu", weights_only=False)
    model = make_tag_unet(K, ik.get("ch", 16), ik.get("depth", 5),
                          ik.get("norm", True))
    if is_tag_checkpoint(ik):
        model.load_state_dict(ik["state"])
    else:
        model.load_plain(ik["state"])
    print(f"TagUNet {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M"
          f" params from {a.init}", flush=True)
    # class weights exactly as detector_train (same random sequence)
    counts = np.zeros(K, np.int64)
    for i in random.sample(range(n), min(300 if K == len(T.PIX_CLASSES)
                                         else 4000, n)):
        for k, c in zip(*np.unique(Y8[i].numpy(), return_counts=True)):
            counts[k] += c
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    w[0] = w[0] * 0.1
    present = counts > 0
    w = w / w[present].mean()
    w[~present] = 1.0
    w = np.clip(w, 0.1, 8.0)
    dev = torch.device(a.device)
    weight = torch.from_numpy(w.astype(np.float32)).to(dev)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ce = nn.CrossEntropyLoss(weight=weight)
    on_dev = dev.type == "cpu" or X8.numel() * 2 < 6e9
    X = X8.to(dev) if on_dev else X8.pin_memory()
    Y = Y8.to(dev) if on_dev else Y8.pin_memory()
    ckpt = os.path.join(a.out, "ckpt.pt")
    ep0, t0 = 0, time.time()
    if a.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        if st["n"] != n or st["epochs"] != a.epochs:
            sys.exit(f"{ckpt} belongs to another run")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        ep0 = st["epoch"]
        t0 -= st["seconds"]
        print(f"  resumed after epoch {ep0}", flush=True)
    B = a.batch
    for ep in range(ep0, a.epochs):
        g = torch.Generator().manual_seed(a.seed * 1000 + ep)
        order = torch.randperm(n, generator=g)
        # the tag of a crop is dropped to unknown with probability --drop
        gd = torch.Generator().manual_seed(a.seed * 1000 + ep + 500)
        drop = torch.rand(n, generator=gd) < a.drop
        tg_ep = torch.where(drop, torch.full_like(TG, -1), TG)
        tot = torch.zeros((), device=dev)
        for s0 in range(0, n, B):
            idx = order[s0:s0 + B]
            tb = tg_ep[idx].to(dev)
            if on_dev:
                idx = idx.to(dev)
            xb = X[idx].to(dev, non_blocking=True)
            yb = Y[idx].to(dev, non_blocking=True)
            im = (xb.float() / 255 - 0.5).mul_(2).unsqueeze(1)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=a.amp and dev.type != "cpu"):
                out = model(im, tb)
            loss = ce(out.float(), yb.long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            tot += loss.detach() * len(idx)
        sched.step()
        print(f"  epoch {ep + 1}/{a.epochs} loss {tot.item() / n:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep + 1, "n": n,
                    "epochs": a.epochs, "seconds": time.time() - t0},
                   ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
    model.to("cpu")
    path = os.path.join(a.out, "unet_det.pt")
    torch.save({"state": model.state_dict(), "classes": T.classes(),
                "ch": ik.get("ch", 16), "depth": ik.get("depth", 5),
                "norm": ik.get("norm", True), "tags": TAGS,
                "tag_drop": a.drop, "lr": a.lr, "crops": n,
                "epochs": a.epochs, "batch": B, "init": a.init,
                "load_crops": a.load_crops,
                "labels": "cls5" if labels == "v5" else "cls4"}, path)
    print(f"model -> {path}")


# --------------------------------------------------------------------------
# auto-detector

# page rules (thresholds set on the sources listed in the TYPE-TAG log
# entry; see cmd_auto)
QUANT_1BIT = 0.9         # mid greys on <= 8 levels (see _grey_quantized)
BORN_PAPER = 0.98        # share of light pixels that are exactly 255
BORN_SPECKS = 2.0        # specks per megapixel
PHOTO_BG = 12.0          # spread of the paper grey over the page (p95-p5)
PHOTO_BEND = 1.0         # staff-line bend between page thirds, in sp


def _paper_spread(g):
    """Spread (p95 - p5) of the local paper grey: the median of the light
    pixels of each cell of an 8x8 grid.  Scans: nearly flat; photos:
    shading and glare."""
    h, w = g.shape
    vals = []
    for i in range(8):
        for j in range(8):
            c = g[i * h // 8:(i + 1) * h // 8, j * w // 8:(j + 1) * w // 8]
            if c.size == 0:
                continue
            thr = np.percentile(c, 60)
            light = c[c >= thr]
            if light.size:
                vals.append(float(np.median(light)))
    v = np.array(vals)
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if v.size else 0.0


def _line_bend(g):
    """Staff-line shape without a detector: the row profile of dark pixels
    in the left, middle and right third of the page; the vertical shift that
    best aligns left->middle and middle->right (cross-correlation of the
    profiles, staff lines dominate them).  Returns (bend, skew) in staff
    spaces: skew = mean shift per third, bend = difference of the two
    shifts (a straight but rotated page has bend 0).  None when no staff
    space is found."""
    from . import staffspace
    sp = staffspace.estimate(g)[0]
    if not sp:
        return None
    dark = (g < min(128, np.percentile(g, 30))).astype(np.float32)
    h, w = dark.shape
    prof = []
    for k in range(3):
        p = dark[:, k * w // 3:(k + 1) * w // 3].sum(1)
        p = p - p.mean()
        prof.append(p)
    lim = int(max(2, min(h // 4, 3 * sp)))

    def shift(a, b):
        best, bk = None, 0
        for s in range(-lim, lim + 1):
            if s >= 0:
                v = float((a[s:] * b[:h - s]).sum())
            else:
                v = float((a[:h + s] * b[-s:]).sum())
            if best is None or v > best:
                best, bk = v, s
        return bk
    s1, s2 = shift(prof[0], prof[1]), shift(prof[1], prof[2])
    return abs(s1 - s2) / sp, abs(s1 + s2) / 2 / sp


def _grey_quantized(g):
    """Share of the mid-grey pixels (41..214) that fall on the 8 most common
    mid-grey values.  A 1-bit scan resampled to the page raster has only a
    few grey levels (box filter over 1-bit pixels): ~1.0; antialiased vector
    renders and grey scans: 0.1-0.3; 1.0 also when there is no mid grey."""
    mid = g[(g > 40) & (g < 215)]
    if mid.size < 100:
        return 1.0
    hist = np.bincount(mid, minlength=256)
    return float(np.sort(hist)[-8:].sum() / mid.size)


def _specks(g):
    """Dark components of at most 4 px per megapixel (paper noise)."""
    import cv2
    b = (g < 128).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    return float((st[1:, 4] <= 4).sum()) / (g.size / 1e6)


def page_tag(gray):
    """Deterministic tag of one page image (uint8 grey) from its pixels
    alone (no file metadata):
      grey levels quantized (1-bit pixels resampled) -> 1bit;
      uneven paper (shading, glare) or strongly bent staff lines -> photo;
      paper exactly white and no specks (a clean render) -> born;
      otherwise scan.
    Returns the features and 'tag'."""
    g = gray
    if g.ndim == 3:
        import cv2
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    light = g[g >= 200]
    paper255 = float((light == 255).mean()) if light.size else 0.0
    quant = _grey_quantized(g)
    specks = _specks(g)
    spread = _paper_spread(g)
    lb = _line_bend(g)
    bend, skew = lb if lb else (0.0, 0.0)
    f = {"quant": round(quant, 3), "paper255": round(paper255, 4),
         "specks_mp": round(specks, 1), "paper_spread": round(spread, 1),
         "bend_sp": round(bend, 2), "skew_sp": round(skew, 2)}
    if quant >= QUANT_1BIT:
        t = "1bit"
    elif spread >= PHOTO_BG or bend >= PHOTO_BEND:
        t = "photo"
    elif paper255 >= BORN_PAPER and specks < BORN_SPECKS:
        t = "born"
    else:
        t = "scan"
    f["tag"] = t
    return f


def source_tag(path, pages=None):
    """Tag of a source file from its metadata, None when the file does not
    decide it (then the pages do).  PDF: a page without a raster image
    covering half of it is vector (born); the page images 1 bit per pixel
    (CCITT, JBIG2, 1-bit) -> 1bit.  Image: PIL mode '1' -> 1bit; camera
    EXIF (Make/Model) -> photo.  Returns (tag, evidence)."""
    low = path.lower()
    if low.endswith(".pdf"):
        import subprocess
        out = subprocess.run(["pdfimages", "-list", path],
                             capture_output=True, text=True).stdout
        sizes = subprocess.run(["pdfinfo", "-l", "9999", path],
                               capture_output=True, text=True).stdout
        pdims = {}
        for l in sizes.splitlines():
            m = re.match(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", l)
            if m:
                pdims[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        big = {}
        for l in out.splitlines()[2:]:
            p = l.split()
            if len(p) < 13 or p[2] not in ("image", "stencil"):
                continue
            try:
                pg, w, h, bpc = int(p[0]), int(p[3]), int(p[4]), int(p[7])
                k = 11 if p[10] == "[inline]" else 12   # no object ID
                xp, yp = float(p[k]), float(p[k + 1])
            except ValueError:            # a row pdfimages could not size
                continue
            pw, ph = pdims.get(pg, (595, 842))
            cover = (w / max(xp, 1) * 72) * (h / max(yp, 1) * 72) / (pw * ph)
            if cover >= 0.5:
                big.setdefault(pg, []).append(bpc)
        sel = pages or sorted(pdims)
        n_vec = sum(1 for pg in sel if pg not in big)
        n_1 = sum(1 for pg in sel if pg in big and max(big[pg]) == 1)
        n_g = len(sel) - n_vec - n_1
        ev = {"pages": len(sel), "vector": n_vec, "bpc1": n_1, "grey": n_g}
        if n_vec * 2 > len(sel):
            return "born", ev
        if n_1 * 2 > len(sel):
            return "1bit", ev
        return None, ev
    try:
        from PIL import Image
        im = Image.open(path)
        ev = {"mode": im.mode}
        if im.mode == "1":
            return "1bit", ev
        ex = im.getexif()
        make, model = ex.get(271), ex.get(272)
        if make or model:
            ev["camera"] = f"{make} {model}".strip()
            return "photo", ev
        return None, ev
    except Exception as e:                       # noqa: BLE001
        return None, {"error": str(e)}


def combine(src_tag, page_tags):
    """Source tag when the file decides it, else the most common page tag
    (ties in TAGS order)."""
    if src_tag:
        return src_tag
    from collections import Counter
    c = Counter(page_tags)
    if not c:
        return "unknown"
    return max(TAGS, key=lambda t: (c.get(t, 0), -TAGS.index(t)))


def manifest_tag(source):
    """Work-manifest override: the source's "image_type" field."""
    t = (source or {}).get("image_type")
    return t if t in TAGS else None


def work_tags(work_json):
    """{source: (tag, how)} for an omrpipe work manifest: the source's
    "image_type" field when set (override), else the source file's metadata;
    None when neither decides (then the pages' majority would)."""
    w = json.load(open(work_json))
    base = os.path.dirname(os.path.abspath(work_json))
    out = {}
    for name, s in w.get("sources", {}).items():
        t = manifest_tag(s)
        if t:
            out[name] = (t, "manifest")
            continue
        files = [s["file"]] if s.get("file") else list(s.get("files", []))
        tags = [source_tag(os.path.join(base, f))[0] for f in files]
        tags = [x for x in tags if x]
        out[name] = (combine(None, tags) if tags else None, "file")
    return out


def cmd_auto(a):
    import cv2
    if a.work:
        for k, v in work_tags(a.work).items():
            print(f"{k}\t{v[0]}\t{v[1]}")
        return
    rows = []
    for p in a.paths:
        if p.lower().endswith(".pdf"):
            t, ev = source_tag(p)
            rows.append({"path": p, "source": t, "evidence": ev})
            print(json.dumps(rows[-1]))
            continue
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        st, ev = source_tag(p)
        f = page_tag(g) if g is not None else {"tag": None}
        rows.append({"path": p, "source": st, "evidence": ev, **f})
        print(json.dumps(rows[-1]))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=0)


# --------------------------------------------------------------------------
# run a script with tag models

def cmd_run(argv):
    import runpy
    script = os.path.abspath(argv[0])
    sdir = os.path.dirname(script)
    sys.path.insert(0, sdir)       # the script's own modules win, as before
    if HERE not in sys.path:
        sys.path.append(HERE)
    import cv2
    import torch
    from . import detector as ev
    mode = os.environ.get("E11_TAG", "unknown")
    rules = None
    if mode.startswith("rules:"):
        rules = json.load(open(mode[6:]))
        mode = "rules"
    elif mode not in TAGS + ("unknown", "auto"):
        sys.exit(f"E11_TAG={mode}?")
    log = os.environ.get("E11_TAG_LOG")
    tagged = []
    orig_load = ev.load_model

    def load_model(path, fine=False):
        if "," in path or path.startswith("ondemand:") or \
                path.endswith(".onnx"):
            return orig_load(path, fine)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not is_tag_checkpoint(ck):
            return orig_load(path, fine)
        m = load_tag_model(ck)
        m.tag_mode, m.tag_rules, m.tag_log = mode, rules, log
        tagged.append(m)
        if len(ck["classes"]) == len(ev.PIX_CLASSES_V5) and not fine:
            return ev.CollapseV4(m).eval()
        return m
    ev.load_model = load_model
    # the page: the last image read before a prediction
    last = {"path": None}
    orig_imread = cv2.imread

    def imread(p, *a, **k):
        last["path"] = os.path.abspath(str(p))
        return orig_imread(p, *a, **k)
    cv2.imread = imread

    def hook(fn):
        def wrapped(model, gray, *a, **k):
            for m in tagged:
                m.set_page(gray, last["path"])
            return fn(model, gray, *a, **k)
        return wrapped
    ev.predict_logits = hook(ev.predict_logits)
    # reader_data reads E11C_OUT / E11C_WORK when it is imported, and scripts
    # set them before their import (tz_eval_det.py): patch it on its first
    # import instead of importing it here
    import importlib.abc
    import importlib.machinery

    class _Patch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "reader_data":
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None:
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(mod):
                orig_exec(mod)
                mod.predict_dev = hook(mod.predict_dev)
            spec.loader.exec_module = exec_module
            return spec
    if "reader_data" in sys.modules:
        sys.modules["reader_data"].predict_dev = hook(
            sys.modules["reader_data"].predict_dev)
    else:
        sys.meta_path.insert(0, _Patch())
    # readers: a tagged reader checkpoint loads as TagReader, tag E11_RTAG
    rmode = os.environ.get("E11_RTAG", "unknown")
    if rmode not in TAGS + ("unknown",):
        sys.exit(f"E11_RTAG={rmode}?")
    try:
        from . import reader_model as RM
    except ImportError:
        RM = None
    if RM is not None:
        orig_rload = RM.load

        def rload(path, device="cpu"):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if "tags" not in ck:
                return orig_rload(path, device)
            from . import reader_tag
            m = reader_tag.load_tag_reader(ck, device)
            m.set_tag(rmode)
            if log:
                with open(log, "a") as f:
                    f.write(f"reader {path}\t{rmode}\n")
            return m, ck
        RM.load = rload
    # child scripts (e11_rhythm_eval.py runs the checker) run wrapped too
    import subprocess
    orig_run = subprocess.run

    def sub_run(args, *a, **k):
        if isinstance(args, (list, tuple)) and len(args) > 1 and \
                args[0] == sys.executable and str(args[1]).endswith(".py"):
            args = [args[0], os.path.abspath(__file__), "run"] + \
                [str(x) for x in args[1:]]
        return orig_run(args, *a, **k)
    subprocess.run = sub_run
    sys.argv = [script] + argv[1:]
    runpy.run_path(script, run_name="__main__")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        return cmd_run(sys.argv[2:])
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("crops")
    s.add_argument("--synth", default=os.path.normpath(os.path.join(
        HERE, "..", "..", "..", "..", "work", "synth")))
    s.add_argument("--labels", default="v5")
    s.add_argument("--variants", required=True)
    s.add_argument("--crops", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--rot-aug", type=float, default=0.0)
    s.add_argument("--thicken", type=float, default=0.0)
    s.add_argument("--split-workers", type=int, required=True,
                   help="--workers of the original --save-crops run (it "
                        "decides the seeds)")
    s.add_argument("--procs", type=int, default=4)
    s.add_argument("--compare", default=None)
    s.add_argument("--save-crops", default=None)
    s.add_argument("--out", required=True)
    s = sub.add_parser("subset")
    s.add_argument("tags")
    s.add_argument("n", type=int)
    s.add_argument("--full")
    s.add_argument("--compare")
    s.add_argument("--out", required=True)
    s = sub.add_parser("train")
    s.add_argument("--load-crops", required=True)
    s.add_argument("--tags", required=True)
    s.add_argument("--init", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--drop", type=float, default=0.2)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--clip", type=float, default=1.0)
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--device", default="cpu")
    s.add_argument("--amp", action="store_true")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--seed", type=int, default=9)
    s = sub.add_parser("auto")
    s.add_argument("paths", nargs="*")
    s.add_argument("--work", default=None,
                   help="an omrpipe work.json: one tag per source")
    s.add_argument("--json")
    a = ap.parse_args()
    {"crops": cmd_crops, "subset": cmd_subset, "train": cmd_train,
     "auto": cmd_auto}[a.cmd](a)


if __name__ == "__main__":
    main()
