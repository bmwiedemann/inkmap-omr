#!/usr/bin/env python3
"""E11c reader with the image-type tag (opt-in experiment, TYPE-TAG).

TagReader = reader_model.Reader plus a learned vector per tag (born, scan,
1bit, photo; page_tag.TAGS) added to every encoder position after the stem
(the same as one-hot tag planes into the stem's projection).  "unknown" adds
nothing; the vectors start at zero, so a TagReader made from a reader
checkpoint reads exactly as that reader until it is trained.

  reader_tag.py finetune ...   reader_finetune.py's loop (same batches, same
      augmentation, same schedule; deterministic on the CPU) with the tag:
      synthetic strips get the tag of the degraded variant they were cut
      from (MAPS-*.jsonl "var" of the strip's page), real staves the tag of
      their source (--real-tag nba=1bit,...); --drop of the strips (20 %)
      train with unknown.  --no-tag trains a plain Reader on the very same
      batches (the control).

At inference page_tag.py run loads a TagReader through reader_model.load; its
tag comes from INKMAP_RTAG (a tag or unknown, fixed for the run).
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from .page_tag import TAGS, VARIANT_TAG, tag_index  # noqa: E402


def make_tag_reader(cfg, ntag=len(TAGS)):
    import torch
    import torch.nn as nn
    from .reader_model import Reader, sinus, DOWN

    class TagReader(Reader):
        def __init__(self):
            super().__init__(**cfg)
            self.ntag = ntag
            self.tag_emb = nn.Parameter(torch.zeros(ntag, self.d))
            self.tag = None                  # index, None = unknown
            self.batch_tags = None           # LongTensor [B] for training

        def set_tag(self, t):
            i = tag_index(t)
            self.tag = None if i < 0 else i

        def encode(self, x, widths):
            m = self.stem(x)
            tb = self.batch_tags
            if tb is not None:
                oh = torch.zeros(m.shape[0], self.ntag + 1, device=m.device,
                                 dtype=m.dtype)
                oh[torch.arange(m.shape[0], device=m.device),
                   torch.where(tb < 0, self.ntag, tb)] = 1
                m = m + (oh[:, :self.ntag] @ self.tag_emb.to(m.dtype))[:, None]
            elif self.tag is not None:
                m = m + self.tag_emb[self.tag].to(m.dtype)[None, None]
            s = m.shape[1]
            m = m + sinus(s, self.d, m.device)[None].to(m.dtype)
            n = torch.div(widths + DOWN - 1, DOWN, rounding_mode="floor")
            mask = (torch.arange(s, device=m.device)[None, :] < n[:, None])
            mask = mask[:, None, None, :]
            m = self.drop(m)
            for l in self.enc:
                m = l(m, mask)
            return self.enc_norm(m), mask

    return TagReader()


def load_tag_reader(ck, device="cpu"):
    m = make_tag_reader(ck["cfg"], len(ck["tags"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def synth_tags(synth_dir):
    """(page, variant index) -> tag from the maps-*.jsonl of a strip dir."""
    out = {}
    for f in sorted(glob.glob(os.path.join(synth_dir, "maps-*.jsonl"))):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if "var" in r:
                out[(int(r["page"]), int(r.get("v", 0)))] = \
                    VARIANT_TAG.get(r["var"])
    return out


def cmd_finetune(a):
    import torch
    import torch.nn.functional as F
    from . import reader_finetune as FT
    from . import reader_real as R
    from . import reader_train as TR
    from .reader_model import Reader, strip_input
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    mode = ck.get("input", "maps")
    if a.no_tag:
        model = Reader(**ck["cfg"])
        model.load_state_dict(ck["model"])
    else:
        model = make_tag_reader(ck["cfg"])
        if "tags" in ck:
            model.load_state_dict(ck["model"])
        else:
            missing, extra = model.load_state_dict(ck["model"], strict=False)
            assert list(missing) == ["tag_emb"] and not extra, (missing, extra)
    model.to(a.device)
    reals, stat = FT.real_items(a) if a.real_n else ([], {})
    say("real: " + json.dumps(stat, sort_keys=True))
    rtag = dict(kv.split("=") for kv in a.real_tag.split(",") if kv)
    stags = synth_tags(a.synth)
    synth = [it for it in TR.load_index(a.synth, a.max_tok, workers=4)
             if it[2] % 20 != 0]
    if a.pages_list:
        keep = {int(x) for x in open(a.pages_list).read().split()}
        synth = [it for it in synth if it[2] in keep]
    rs = random.Random(f"{a.seed}/pool")
    rs.shuffle(synth)
    synth = synth[:a.synth_pool]

    def stag(path, page):
        v = int(os.path.basename(path)[:-4].split("-")[1])
        return stags.get((page, v))
    from collections import Counter
    say(f"synthetic pool {len(synth)}; tags "
        f"{dict(Counter(str(stag(p, pg)) for p, _j, pg, *_ in synth))}; "
        f"real tags {rtag}; drop {a.drop}; no_tag {a.no_tag}; batch "
        f"{a.real_n} real + {a.synth_n} synthetic; {a.steps} steps; lr {a.lr}")
    # the tag vectors start at zero; --tag-lr gives them their own rate
    tagp = [p for n, p in model.named_parameters() if n == "tag_emb"]
    rest = [p for n, p in model.named_parameters() if n != "tag_emb"]
    groups = [{"params": rest, "scale": 1.0}]
    if tagp:
        groups.append({"params": tagp, "scale": (a.tag_lr or a.lr) / a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.98))

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(
            math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))

    model.train()
    t0, cpu0 = time.time(), time.process_time()
    order, pos = [], 0
    run = [0.0, 0.0, 0]
    for step in range(a.steps):
        rng = random.Random(f"{a.seed}/s/{step}")
        # the tag draw has its own stream: batches equal --no-tag's
        trng = random.Random(f"{a.seed}/tag/{step}")
        batch = []
        for _ in range(a.real_n if reals else 0):
            if pos >= len(order):
                order = list(range(len(reals)))
                random.Random(f"{a.seed}/e/{step}").shuffle(order)
                pos = 0
            r, ids, w = reals[order[pos]]
            pos += 1
            z = np.load(R.strip_file(a.real, r["id"]))
            maps, grey = FT.augment(z[f"m{r['j']}"], z[f"g{r['j']}"], rng,
                                    False)
            batch.append((strip_input(maps, grey, mode), ids, w, 1,
                          rtag.get(r["src"])))
        while len(batch) < a.real_n + a.synth_n:
            path, j, page, _src, ids, _w = synth[rng.randrange(len(synth))]
            z = np.load(path)
            maps, grey = FT.augment(z[f"m{j}"], z[f"g{j}"], rng, True)
            batch.append((strip_input(maps, grey, mode), ids,
                          [1.0] * (len(ids) - 1), 0, stag(path, page)))
        b = len(batch)
        wmax = (max(x.shape[2] for x, *_ in batch) + 127) // 128 * 128
        xs = torch.zeros(b, batch[0][0].shape[0], batch[0][0].shape[1], wmax)
        if mode in ("maps", "both"):
            xs[:, 0] = 1.0
        widths = torch.zeros(b, dtype=torch.long)
        tmax = max(len(it[1]) for it in batch)
        ts = torch.zeros(b, tmax, dtype=torch.long)
        ws = torch.zeros(b, tmax - 1)
        isreal = torch.zeros(b, tmax - 1, dtype=torch.bool)
        tg = torch.full((b,), -1, dtype=torch.long)
        for i, (x, ids, w, real, t) in enumerate(batch):
            xs[i, :, :, :x.shape[2]] = x
            widths[i] = x.shape[2]
            ts[i, :len(ids)] = torch.tensor(ids)
            ws[i, :len(w)] = torch.tensor(w)
            isreal[i] = bool(real)
            if trng.random() >= a.drop:
                tg[i] = tag_index(t)
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["scale"]
        xs, widths, ts, ws, isreal = (xs.to(a.device), widths.to(a.device),
                                      ts.to(a.device), ws.to(a.device),
                                      isreal.to(a.device))
        if not a.no_tag:
            model.batch_tags = tg.to(a.device)
        lo = model(xs, widths, ts[:, :-1])
        ce = F.cross_entropy(lo.reshape(-1, lo.shape[-1]),
                             ts[:, 1:].reshape(-1), reduction="none",
                             label_smoothing=0.05).reshape(b, tmax - 1)
        loss = (ce * ws).sum() / ws.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            wr, wsn = ws * isreal, ws * ~isreal
            run[0] += float((ce * wr).sum() / wr.sum().clamp(min=1))
            run[1] += float((ce * wsn).sum() / wsn.sum().clamp(min=1))
            run[2] += 1
        if (step + 1) % 25 == 0 or step + 1 == a.steps:
            say(f"step {step + 1}/{a.steps} loss real {run[0] / run[2]:.4f} "
                f"synth {run[1] / run[2]:.4f} wall {time.time() - t0:.0f} s")
            run = [0.0, 0.0, 0]
    if not a.no_tag:
        model.batch_tags = None
    meta = {"init": os.path.basename(a.init), "args": vars(a), "real": stat,
            "wall_s": round(time.time() - t0),
            "cpu_s": round(time.process_time() - cpu0)}
    model.to("cpu")
    out = {"model": model.state_dict(), "cfg": model.cfg, "input": mode,
           "finetune": meta}
    if not a.no_tag:
        out["tags"] = TAGS
    torch.save(out, os.path.join(a.out, "reader.pt"))
    json.dump(meta, open(os.path.join(a.out, "finetune.json"), "w"),
              indent=1, sort_keys=True)
    say("done " + json.dumps({k: meta[k] for k in ("wall_s", "cpu_s")}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("finetune")
    s.add_argument("--init", required=True)
    s.add_argument("--real", required=True)
    s.add_argument("--synth", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--gold", default="scan")
    s.add_argument("--src", default="nba,bga")
    s.add_argument("--mvts", default=None)
    s.add_argument("--max-bars", type=int, default=0)
    s.add_argument("--keep-recur", action="store_true")
    s.add_argument("--real-n", type=int, default=6)
    s.add_argument("--synth-n", type=int, default=6)
    s.add_argument("--steps", type=int, default=500)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--warmup", type=int, default=30)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="cpu")
    s.add_argument("--max-tok", type=int, default=320)
    s.add_argument("--synth-pool", type=int, default=6000)
    s.add_argument("--pages-list", default=None,
                   help="file of synthetic page numbers to draw from (a "
                        "fixed snapshot of a strip dir still being written)")
    s.add_argument("--real-tag", default="nba=1bit,bga=1bit,bga2=1bit,"
                   "rosler=1bit,sibley=1bit")
    s.add_argument("--drop", type=float, default=0.2)
    s.add_argument("--no-tag", action="store_true")
    s.add_argument("--tag-lr", type=float, default=0.0,
                   help="learning rate of the tag vectors (default --lr)")
    a = ap.parse_args()
    cmd_finetune(a)


if __name__ == "__main__":
    main()
