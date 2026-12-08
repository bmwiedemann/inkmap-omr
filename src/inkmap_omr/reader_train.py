#!/usr/bin/env python3
"""E11c reader: training on the synthetic staff strips (reader_data.py maps).

Device-agnostic (cuda with bf16 autocast, or cpu) and resumable: the
checkpoint holds model, optimizer, step and position in the epoch; batch
order is a function of (seed, epoch), so a restart continues the same run.

Split: pages with index % 20 == 0 are the synthetic validation set (other
random music; their BWV-sourced staves may quote bars that training pages
also quote, so the report separates the two sources).

The input channels are the detector's classes as the strips have them (17
for L+M, 32 for labels v5).  Strips that start with a metre context token
(reader_tokens: ctx:A/B) are trained with the context given as decoder input
for 70 % of the strips and hidden (ctx:?) for the rest; the target is the
true metre either way.

Usage:
  reader_train.py --out DIR [--data DIR] [--input maps|image|both]
                [--epochs 30] [--batch 24] [--device cuda] [--amp]
                [--d 384 --enc 6 --dec 3]
"""
import argparse
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from .reader_model import Reader, strip_input  # noqa: E402

MAX_W = 2048
CTX_DROP = 0.3            # share of training strips with the metre hidden


def _file_meta(args):
    path, n = args
    from .reader_data import strip_check
    try:
        z = np.load(path)
        return os.path.basename(path), [
            [int(z[f"g{j}"].shape[1]), bool(strip_check(z[f"m{j}"])[0])]
            for j in range(n)]
    except Exception:
        return os.path.basename(path), None


def load_index(data, max_tok, workers=6):
    """[(npz, j, page, src, token ids, width)] of all usable strips: not too
    wide or long, and with the staff where it belongs (reader_data.strip_check
    drops the strips whose staff the finder placed a line off or let
    drift).  Widths and checks are cached in meta.json."""
    labels = {}
    for f in sorted(os.listdir(data)):
        if f.startswith("labels-") and f.endswith(".jsonl"):
            for line in open(os.path.join(data, f)):
                r = json.loads(line)
                labels[r["page"]] = r
    meta = {}
    mf = os.path.join(data, "meta.json")
    if os.path.exists(mf):
        meta = json.load(open(mf))
    sdir = os.path.join(data, "strips")
    files = [f for f in sorted(os.listdir(sdir))
             if f.endswith(".npz") and int(f[1:6]) in labels]
    todo = [(os.path.join(sdir, f), len(labels[int(f[1:6])]["staves"]))
            for f in files if f not in meta]
    if todo:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for name, m in pool.imap_unordered(_file_meta, todo, 16):
                meta[name] = m
        json.dump(meta, open(mf, "w"))
    out = []
    stat = {"files": 0, "unreadable": 0, "strips": 0, "staff_off": 0,
            "too_long": 0}
    for f in files:
        page = int(f[1:6])
        if meta.get(f) is None:
            stat["unreadable"] += 1
            continue
        stat["files"] += 1
        for j, st in enumerate(labels[page]["staves"]):
            ids = [T.TOK[t] for t in st["tokens"]]
            w, ok = meta[f][j]
            stat["strips"] += 1
            if not ok:
                stat["staff_off"] += 1
            elif len(ids) > max_tok or w > MAX_W:
                stat["too_long"] += 1
            else:
                out.append((os.path.join(sdir, f), j, page, st["src"], ids,
                            w))
    load_index.stat = stat
    return out


def extend_barlines(maps, grey, rng):
    """Score look: in a full score the barlines run on above and/or below
    the staff (system barlines), and the system starts with a line or a
    bracket.  The synthetic staves are single: draw those lines into the
    strip (class 10 = structure; with the 32 classes of labels v5: 26 =
    barline), in place.  Barlines are the thin columns that are barline
    through the whole staff."""
    h = maps.shape[1]
    c, half = h // 2, h // 8               # staff = centre +- 2 spaces
    bl = 26 if maps.shape[0] > 17 else 10
    col = maps[bl, c - half:c + half].astype(np.float32).mean(0) / 255
    on = col >= 0.3
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    mode = rng.choice(["both", "both", "up", "down"])
    rows = np.zeros(h, bool)
    if mode in ("both", "up"):
        rows[:c - half] = True
    if mode in ("both", "down"):
        rows[c + half:] = True
    # not in the first 8 spaces: the clef has thin full-height strokes too
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2])
            if b - a <= 5 and a >= 64]
    if rng.random() < 0.6 and maps.shape[2] > 40:   # system start line
        x = rng.randint(6, 12)
        w = rng.choice([1, 2, 2, 4])
        col = col.copy()
        col[x:x + w] = 1.0
        runs.append((x, x + w))
    for a, b in runs:
        v = col[a:b][None, :]
        keep = 1.0 - v
        blk = maps[:, rows, a:b].astype(np.float32) * keep
        blk[bl] = np.maximum(blk[bl], 255 * v)
        maps[:, rows, a:b] = np.clip(blk + 0.5, 0, 255).astype(np.uint8)
        g = grey[rows, a:b].astype(np.float32)
        grey[rows, a:b] = np.minimum(g, 255 * keep).astype(np.uint8)


class Strips(torch.utils.data.Dataset):
    def __init__(self, items, mode, augment, seed=0):
        self.items, self.mode, self.augment, self.seed = \
            items, mode, augment, seed
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, j, _page, _src, ids, _w = self.items[i]
        z = np.load(path)
        maps, grey = z[f"m{j}"], z[f"g{j}"]
        # the metre context is an INPUT (forced first token): in training
        # it is hidden (ctx:?) for some strips, so the reader also works
        # when the caller does not know the metre.  The target keeps the
        # true metre: the reader's guess of it comes for free.
        ctx_in = ids[1]
        if self.augment:
            rng = random.Random(f"{self.seed}/{self.epoch}/{i}")
            if rng.random() < CTX_DROP and \
                    T.VOCAB[ids[1]].startswith("ctx:"):
                ctx_in = T.TOK["ctx:?"]
            if rng.random() < 0.6:
                maps, grey = maps.copy(), grey.copy()
                extend_barlines(maps, grey, rng)
            fx = rng.uniform(0.93, 1.07)
            fy = rng.uniform(0.93, 1.05)   # staff-space estimate is +-4 %
            dy = rng.randint(-2, 2)
            h0 = maps.shape[1]
            w = max(16, int(round(maps.shape[2] * fx)))
            h = int(round(h0 * fy))
            maps = np.ascontiguousarray(cv2.resize(
                np.ascontiguousarray(maps.transpose(1, 2, 0)), (w, h),
                interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1))
            grey = cv2.resize(grey, (w, h), interpolation=cv2.INTER_LINEAR)
            if h > h0:                     # crop / pad around the centre
                o = (h - h0) // 2
                maps, grey = maps[:, o:o + h0], grey[o:o + h0]
            elif h < h0:
                o = (h0 - h) // 2
                m2 = np.zeros((maps.shape[0], h0, w), np.uint8)
                m2[0] = 255
                m2[:, o:o + h] = maps
                g2 = np.full((h0, w), 255, np.uint8)
                g2[o:o + h] = grey
                maps, grey = m2, g2
            if dy:
                maps = np.roll(maps, dy, 1)
                grey = np.roll(grey, dy, 0)
                sl = slice(0, dy) if dy > 0 else slice(dy, None)
                maps[:, sl] = 0
                maps[0, sl] = 255
                grey[sl] = 255
        x = strip_input(maps, grey, self.mode)
        return x, torch.tensor(ids), ctx_in


def collate(batch, mode):
    """-> (strips, widths, targets [B, T] starting with <bos>, decoder
    input [B, T]: the targets with the metre context as given)."""
    b = len(batch)
    wmax = max(x[0].shape[2] for x in batch)
    # few distinct tensor shapes: every new one costs a convolution-plan
    # search on the GPU (MIOpen), seconds each
    wmax = (wmax + 127) // 128 * 128
    c = batch[0][0].shape[0]
    xs = torch.zeros(b, c, batch[0][0].shape[1], wmax)
    if mode in ("maps", "both"):
        xs[:, 0] = 1.0                     # padding is paper
    widths = torch.zeros(b, dtype=torch.long)
    tmax = max(len(x[1]) for x in batch)
    ts = torch.zeros(b, tmax, dtype=torch.long)
    for i, (x, t, _c) in enumerate(batch):
        xs[i, :, :, :x.shape[2]] = x
        widths[i] = x.shape[2]
        ts[i, :len(t)] = t
    tin = ts.clone()
    tin[:, 1] = torch.tensor([x[2] for x in batch])
    return xs, widths, ts, tin


def has_ctx(ts):
    """Do these targets start with a metre context token?"""
    return T.VOCAB[int(ts[0, 1])].startswith("ctx:")


def batches(items_idx, items, batch, seed, epoch):
    """Batches of similar width: shuffle, sort chunks by width, shuffle the
    batches.  Deterministic in (seed, epoch)."""
    rng = random.Random(f"{seed}/b/{epoch}")
    idx = list(items_idx)
    rng.shuffle(idx)
    out = []
    chunk = batch * 40
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i:i + chunk], key=lambda k: items[k][5])
        out += [part[j:j + batch] for j in range(0, len(part), batch)
                if j + batch <= len(part)]      # full batches only
    rng.shuffle(out)
    return out


@torch.no_grad()
def evaluate(model, ds, idxs, batch, device, mode, amp, greedy_n=0):
    model.eval()
    tot = corr = 0
    loss = 0.0
    order = sorted(idxs, key=lambda k: ds.items[k][5])
    for i in range(0, len(order), batch):
        xs, widths, ts, tin = collate([ds[k] for k in order[i:i + batch]],
                                      mode)
        xs, widths, ts, tin = xs.to(device), widths.to(device), \
            ts.to(device), tin.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lo = model(xs, widths, tin[:, :-1]).float()
        tgt = ts[:, 1:]
        m = tgt != T.PAD
        loss += float(F.cross_entropy(lo[m], tgt[m], reduction="sum"))
        corr += int((lo.argmax(-1)[m] == tgt[m]).sum())
        tot += int(m.sum())
    res = {"val_loss": loss / max(1, tot), "val_tok_acc": corr / max(1, tot)}
    if greedy_n:
        ok = n = 0
        sub = order[::max(1, len(order) // greedy_n)][:greedy_n]
        for i in range(0, len(sub), batch):
            xs, widths, ts, tin = collate([ds[k] for k in sub[i:i + batch]],
                                          mode)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                ids, _p = model.greedy_batch(
                    xs.to(device), widths.to(device),
                    max_len=ts.shape[1] + 8,
                    prefix=tin[:, 1:2].to(device) if has_ctx(ts) else None)
            for a, b in zip(ids.tolist(), ts.tolist()):
                a = [t for t in a if t != T.PAD]
                b = [t for t in b[1:] if t != T.PAD]
                ok += a == b
                n += 1
        res["val_staff_exact"] = ok / max(1, n)
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input", default="maps",
                    choices=["maps", "image", "both"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--enc", type=int, default=6)
    ap.add_argument("--dec", type=int, default=3)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--stem", type=int, default=64,
                    help="stem base channels (c, 2c, 3c, 4c)")
    ap.add_argument("--max-tok", type=int, default=320)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--vram", type=float, default=0.0,
                    help="cap on this process's share of the GPU memory")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only this many training strips (smoke test)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    if a.data is None:
        from .reader_data import OUT
        a.data = OUT
    os.makedirs(a.out, exist_ok=True)
    amp = a.amp and a.device.startswith("cuda")

    items = load_index(a.data, a.max_tok)
    val_idx = [i for i, it in enumerate(items) if it[2] % 20 == 0]
    tr_idx = [i for i, it in enumerate(items) if it[2] % 20 != 0]
    if a.limit:
        tr_idx = tr_idx[:a.limit]
    nmap = int(np.load(items[0][0])["m0"].shape[0])    # detector classes
    cin = {"maps": nmap, "image": 1, "both": nmap + 1}[a.input]
    if a.device.startswith("cuda") and a.vram:
        torch.cuda.set_per_process_memory_fraction(a.vram)
    model = Reader(cin=cin, d=a.d, enc=a.enc, dec=a.dec, heads=a.heads,
                   ff=4 * a.d, stem=a.stem).to(a.device)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.98))
    steps_ep = math.ceil(len(tr_idx) / a.batch)
    total = steps_ep * a.epochs

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(
            math.pi * (s - a.warmup) / max(1, total - a.warmup))))

    ck_path = os.path.join(a.out, "ckpt.pt")
    step = epoch0 = pos0 = 0
    spent = 0.0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, epoch0, pos0, spent = ck["step"], ck["epoch"], ck["pos"], \
            ck.get("spent", 0.0)
        print(f"resumed at step {step} (epoch {epoch0}, batch {pos0})",
              flush=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say("index: " + json.dumps(load_index.stat))
    say(f"strips: train {len(tr_idx)}, val {len(val_idx)}; params "
        f"{nparam / 1e6:.1f} M; input {a.input}; device {a.device} "
        f"amp={amp}; {steps_ep} steps/epoch x {a.epochs}")
    ds = Strips(items, a.input, augment=True, seed=a.seed)
    dv = Strips(items, a.input, augment=False)

    def save(epoch, pos):
        tmp = ck_path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "epoch": epoch, "pos": pos,
                    "cfg": model.cfg, "input": a.input, "spent": spent,
                    "args": vars(a)}, tmp)
        os.replace(tmp, ck_path)

    model.train()
    t_last = time.time()
    for epoch in range(epoch0, a.epochs):
        ds.epoch = epoch
        bl = batches(tr_idx, items, a.batch, a.seed, epoch)
        start = pos0 if epoch == epoch0 else 0
        loader = torch.utils.data.DataLoader(
            ds, batch_sampler=bl[start:], num_workers=a.workers,
            collate_fn=lambda b: collate(b, a.input),
            persistent_workers=False)
        seen = 0
        run_loss = run_n = 0
        t_ep = time.time()
        for bi, (xs, widths, ts, tin) in enumerate(loader, start):
            xs, widths, ts, tin = xs.to(a.device), widths.to(a.device), \
                ts.to(a.device), tin.to(a.device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lo = model(xs, widths, tin[:, :-1])
            loss = F.cross_entropy(lo.float().reshape(-1, lo.shape[-1]),
                                   ts[:, 1:].reshape(-1), ignore_index=T.PAD,
                                   label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            seen += xs.shape[0]
            run_loss += float(loss.detach())
            run_n += 1
            now = time.time()
            spent += now - t_last
            t_last = now
            if step % 100 == 0:
                say(f"ep {epoch} step {step}/{total} loss "
                    f"{run_loss / run_n:.4f} lr {lr_at(step):.2e} "
                    f"{seen / (now - t_ep):.1f} strips/s")
                run_loss = run_n = 0
            if step % a.save_every == 0:
                save(epoch, bi + 1)
        # validation in fp32: with bf16 the validation loss of the
        # prototype jumped between epochs at a learning rate near zero
        res = evaluate(model, dv, val_idx, a.batch, a.device, a.input, False,
                       greedy_n=200 if (epoch % 3 == 2 or
                                        epoch == a.epochs - 1) else 0)
        t_last = time.time()
        say(f"epoch {epoch} done: " + json.dumps(
            {k: round(v, 4) for k, v in res.items()})
            + f" train_time_h {spent / 3600:.2f}")
        save(epoch + 1, 0)
        torch.save({"model": model.state_dict(), "cfg": model.cfg,
                    "vocab": T.VOCAB[:model.cfg["n_vocab"]],
                    "input": a.input, "epoch": epoch + 1, "val": res,
                    "train_time_h": spent / 3600},
                   os.path.join(a.out, "reader.pt"))
    say("training done")


if __name__ == "__main__":
    main()
