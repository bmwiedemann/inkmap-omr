#!/usr/bin/env python3
"""E11c reader as a second opinion in production: read every staff of the
pages of an omrpipe job and say, per bar of the reading, whether the map
reader reads the same notes.

Input is the checker's manifest (omrpipe assemble writes out/manifest.json,
format of check.py --manifest): per page image the bars of each
staff of the reading, with clef, key and the notes and their positions.

Per page: detector v5 (class maps), staves found in its staff mask
(reader_data.find_staves), every staff read by the reader (bar-fill repair
with the part's usual bar length as the valid one), the reader's staff
positions turned into pitches with the clef the reader reads most often on
the part's staves (so a clef the reading got wrong is not copied; --clef
reading: the reading's; --part-clefs P5=C1,...: the work manifest's clef
of the part, which wins over both) and the reading's key (--key own: the one the reader
reads most often; --key N: given, e.g. by the work manifest).  The whole
staff is moved by the octave that makes most of its bars agree (tenor:
treble or treble_8 is not worth a mark on every bar).  Measured on BWV 248
held-out bga/sibley pages (30 Nov 2026): with the reading's clef the reader
agrees with 61 bars homr has wrong (C clefs, key), with its own clef 41; its
own key is worse than the reading's (both misread BGA's soprano signature).
A manifest bar belongs to the found staff nearest to its notes; the
bars of a staff (the reading's bars from the first to the last bar placed
there, bars without notes as rests) are aligned with the reader's bars by
their notes (edit distance, as reader_eval.align_sets), so a bar the reader
splits or skips costs only its neighbours.  A bar is its set of
(onset, midi, duration), ties not compared.

Bars the reading has only rests in (the manifest's "empty" list per page,
which the checker does not read) are placed by their rests and get a word
too: a bar homr read as empty where the reader reads notes disagrees.

Staffs: where the page's homr layout file lies next to its image
(page/pNNN-tT.layout.json), every staff found in the detector's mask is
matched with homr's staffs (centre lines within MATCH staff spaces at the
middle of the found staff). A found staff homr has none for is "missing"
(homr did not read it: a single staff under a two-staff piece, a staff
of a system it cut short); a homr staff none of the found ones matches is
"extra" (the finder missed it, or homr read something that is no staff).

Output (--out): {"version": 1, "model": path, "model_sha256": ...,
 "bars": {manifest bar id: {"agrees": bool, "reading": text,
                            "fill_ok": bool, "conf": float}},
 "pages": [{"image", "staves_found", "staves_used", "bars", "bars_placed",
            "bars_aligned", "staves_layout", "missing": [bbox], "extra": [bbox]}]}
A bar without an entry has no reader opinion (no staff found near it, a
clef the reader cannot write, or no partner in the alignment): that is not
"agrees".

Usage: reader_job.py --manifest out/manifest.json --out out/reader.json
           [--model reader.pt] [--det detector.pt] [--threads 4] [--cache DIR] [--det-runtime onnx]
           [FILE...]
FILE: the page images and layout files the manifest names, given only so that
music-farm uploads them with the task (they are read through the manifest).
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_data as D  # noqa: E402

# reader v4 (1 Dec 2026): v3 fine-tuned on v9gen2 maps with real BWV, Gloria and Requiem bars
DEFAULT_MODEL = os.path.join(D.WORK, "synth", "e11c", "model_v4", "reader.pt")
CLEF = {"G2": "treble", "F4": "bass", "C1": "soprano", "C3": "alto",
        "C4": "tenor", "G2-8": "treble_8"}
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NEAR = 5.0                 # a bar's notes within this many staff spaces of a staff
MATCH = 4.0                # a found staff and a homr staff: centres this close (spaces);
                           # staffs of a system lie 7 or more spaces apart, centre to centre


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def homr_bar(notes):
    """manifest notes of a bar -> (key, length in quarters): key = sorted
    tuple of (onset, midi, dur) of the notes, ("R",) without any; onsets
    run per voice in manifest order, a chord note shares the onset of the
    note before it."""
    cur, last, out = defaultdict(Fraction), {}, []
    for n in notes:
        v, du = n.get("voice") or "1", Fraction(n["dur"])
        if n.get("chord") and v in last:
            on = last[v]
        else:
            on = cur[v]
            cur[v] = on + du
        last[v] = on
        if not n.get("rest") and n.get("step"):
            midi = 12 * (n["octave"] + 1) + STEP[n["step"]] + (n.get("alter") or 0)
            out.append((on, midi, du))
    return (tuple(sorted(set(out))) or ("R",)), max(cur.values(), default=Fraction(0))


def reader_keys(mm, shift=0):
    k = tuple(sorted({(Fraction(e[0]), e[1] + shift, Fraction(e[2])) for e in mm
                      if e[1] is not None}))
    return k or ("R",)


def text(key):
    if key == ("R",):
        return "R"
    return " ".join(f"{float(o):g}:{p}/{float(d):g}" for o, p, d in key)


def align(reading, template, gap=0.7):
    """idx[j] = index in reading of template bar j, or None (as
    reader_eval.align_sets: a pair costs 1 - |common| / |all| notes)."""
    def dist(x, y):
        if x == y:
            return 0.0
        sx, sy = set(x), set(y)
        return 1.0 - len(sx & sy) / max(1, len(sx | sy))
    n, m = len(reading), len(template)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, arg = inf, None
            if i and j:
                c = cost[i - 1][j - 1] + dist(reading[i - 1], template[j - 1])
                if c < best:
                    best, arg = c, "M"
            if i and cost[i - 1][j] + gap < best:
                best, arg = cost[i - 1][j] + gap, "I"
            if j and cost[i][j - 1] + gap < best:
                best, arg = cost[i][j - 1] + gap, "D"
            cost[i][j], back[i][j] = best, arg
    idx = [None] * m
    i, j = n, m
    while i or j:
        if back[i][j] == "M":
            idx[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif back[i][j] == "I":
            i -= 1
        else:
            j -= 1
    return idx


def staff_y(st, x):
    return float(np.interp(x, st[2], st[3]))


def layout_staves(path):
    """homr's staffs of a page from its layout file: [(x0, x1, xs, ys)], the centre
    line (the third of five) as points; [] without the file."""
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None
    out = []
    for system in lay.get("systems", []):
        for st in system.get("staffs", []):
            lines = st.get("lines") or []
            for g in range(0, len(lines) - 4, 5):
                mid = sorted(lines[g + 2])
                if len(mid) < 2:
                    continue
                xs = [float(p[0]) for p in mid]
                ys = [float(p[1]) for p in mid]
                out.append((xs[0], xs[-1], xs, ys))
    return out


def match_staves(found, homr, sp, used=()):
    """(found staffs no homr staff matches and no bar of the reading was placed on
    (`used`: their indices), homr staffs no found one matches), each as a bbox
    [x0, y0, x1, y1] three staff spaces around the centre."""
    def centre(st, x):
        return float(np.interp(x, st[2], st[3]))

    def bbox(st):
        ys = [centre(st, st[0]), centre(st, st[1])]
        return [int(round(st[0])), int(round(min(ys) - 3 * sp)),
                int(round(st[1])), int(round(max(ys) + 3 * sp))]

    def near(a, b):
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        if hi <= lo:                       # no common columns
            return False
        x = (lo + hi) / 2
        return abs(centre(a, x) - centre(b, x)) <= MATCH * sp
    found_left = [bbox(f) for i, f in enumerate(found)
                  if i not in used and not any(near(f, h) for h in homr)]
    homr_left = [bbox(h) for h in homr if not any(near(h, f) for f in found)]
    return found_left, homr_left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    # detector v9gen2 (1 Dec 2026): one general detector (v5 + `--variants general` crops,
    # every crop its own style) instead of per-print ones; bench and BWV scans as v7old,
    # Ricordi reader right 591/676 (v7old 588/666), Requiem hollow heads 119/160 (v7old 33).
    ap.add_argument("--det", default=os.path.join(D.WORK, "synth", "model", "unet_det_N_v9gen2.pt"))
    ap.add_argument("--threads", type=int, default=4)
    # N3 (3 Dec 2026, re-baselined): the greedy decoder runs one token at a time on tiny
    # tensors; more threads only add synchronisation (1 thread 2.5x faster per staff than
    # 4) and change the probabilities in the 6th digit, so the reference outputs are now
    # those of 1 thread
    ap.add_argument("--decode-threads", type=int, default=1,
                    help="torch threads while the reader decodes (default 1; another "
                         "count changes conf in the 4th digit on a few bars)")
    # N3 (2 Dec 2026): the greedy decoder runs ~50 tiny OpenMP regions per token; with
    # libgomp's default spin-waiting a worker that is not on a CPU stalls every region
    # (farm jobs 30-120 min). Passive waiting gives the same bytes (same partitioning).
    ap.add_argument("--omp-wait", choices=("active", "passive"), default="passive",
                    help="OMP_WAIT_POLICY of torch's OpenMP pool (default passive)")
    ap.add_argument("--clef", choices=("own", "reading"), default="own",
                    help="clef and key for the reader's staff positions: its own reading "
                         "(default) or the reading's from the manifest")
    ap.add_argument("--part-clefs", default=None,
                    help="the clef each part has by the work manifest, e.g. P1=G2,P5=C1: "
                         "used for that part instead of the reader's own clef or the "
                         "reading's (homr misreads old C clefs, the reader too)")
    ap.add_argument("--key", default="reading",
                    help="key signature (fifths): 'reading' (the reading's, default), 'own' "
                         "(the one the reader reads most often on the part's staves) or a "
                         "number, e.g. from the work manifest")
    # N3 (3 Dec 2026, re-baselined): the detector runs as its ONNX export (detector_onnx.py;
    # <det stem>.onnx next to the checkpoint, <det stem>.onnx.src = the sha256 of the
    # checkpoint it came from) in onnxruntime, a third less time than torch. Its class maps
    # differ from torch's in a few pixels (conf on 1-2 bars per job), so the runtime is in
    # the output and in the map cache's file names. Without a matching export the
    # checkpoint runs in torch (a note on stderr).
    ap.add_argument("--det-runtime", choices=("onnx", "torch"), default="onnx",
                    help="detector runtime: onnx (default; torch if there is no matching "
                         "export) or torch")
    ap.add_argument("--cache", default=None,
                    help="directory for the detector's class maps (by image hash)")
    ap.add_argument("files", nargs="*",
                    help="page images and layout files, named only so that music-farm "
                         "uploads them")
    a = ap.parse_args()
    told = {}
    for item in (a.part_clefs or "").split(","):
        if "=" in item:
            part, code = item.split("=", 1)
            if CLEF.get(code.strip()):
                told[part.strip()] = CLEF[code.strip()]
    # a model named relative to the work directory (E11C_WORK; the farm engine points it
    # at the models it ships), as a work manifest names them
    for name in ("model", "det"):
        path = getattr(a, name)
        if not os.path.isabs(path) and not os.path.exists(path):
            setattr(a, name, os.path.join(D.WORK, path))
    # read when torch's libgomp loads (torch is imported below, not before)
    os.environ["OMP_WAIT_POLICY"] = a.omp_wait.upper()
    import time
    clock = defaultdict(lambda: [0.0, 0.0])      # phase -> [wall s, process cpu s]

    def tick(phase, t0):
        w, c = time.perf_counter(), time.process_time()
        clock[phase][0] += w - t0[0]
        clock[phase][1] += c - t0[1]
        return w, c
    t0 = time.perf_counter(), time.process_time()
    import cv2
    import torch
    from . import staffspace
    from .detector import load_model
    from .reader_model import load, strip_input
    from .reader_eval import read_strip, staff_bars, repair_fill
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    n_dec = a.decode_threads
    with open(a.manifest, encoding="utf-8") as f:
        man = json.load(f)
    base = os.path.dirname(os.path.abspath(a.manifest))
    model, ck = load(a.model)
    mode_in = ck.get("input", "maps")
    prefix = [T.TOK["ctx:?"]] if model.cfg["n_vocab"] > T.N_VOCAB_V1 else None
    det = None
    det_sha = sha256(a.det)
    det_run, runtime = a.det, "onnx" if a.det.endswith(".onnx") else "torch"
    if a.det_runtime == "onnx" and runtime == "torch":
        onnx = os.path.splitext(a.det)[0] + ".onnx"
        try:
            with open(onnx + ".src", encoding="utf-8") as f:
                src = f.read().split()[0]
        except (OSError, IndexError):
            src = None
        try:
            import onnxruntime  # noqa: F401
            have_ort = True
        except ImportError:
            have_ort = False
        if src == det_sha and os.path.exists(onnx) and have_ort:
            det_run, runtime = onnx, "onnx"
        else:
            print(f"reader_job: no ONNX export of {os.path.basename(a.det)} with a "
                  f"matching .onnx.src (or no onnxruntime); the detector runs in torch",
                  file=sys.stderr)
    # torch's maps keep the old cache names (shared with reader_adapt's label pass)
    det_key = det_sha[:12] + ("-onnx" if runtime == "onnx" and det_run != a.det else "")
    # the usual bar length of every part (the reading's own): the valid fill
    lengths = defaultdict(Counter)
    for page in man["pages"]:
        for b in page["bars"]:
            part = b["id"].split("/")[0]
            lengths[part][homr_bar(b["notes"])[1]] += 1
    usual = {p: c.most_common(1)[0][0] for p, c in lengths.items()}
    result, pages, staves = {}, [], []
    # the bars of rests only, per page image (omrpipe assemble lists them apart, since
    # the checker has nothing to look at there); a page with nothing but those is read too
    empties = {pg["image"]: pg["bars"] for pg in man.get("empty", [])}
    order = [pg["image"] for pg in man["pages"]]
    order += sorted(set(empties) - set(order))
    by_image = {pg["image"]: pg for pg in man["pages"]}
    for image in order:
        page = by_image.get(image, {"image": image, "bars": []})
        img = os.path.normpath(os.path.join(base, page["image"]))
        t0 = tick("setup", t0)
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        cls = None
        if a.cache:
            os.makedirs(a.cache, exist_ok=True)
            # the maps of this image by this detector
            cf = os.path.join(a.cache, sha256(img)[:24] + "-" + det_key + ".npz")
            if os.path.exists(cf):
                cls = np.load(cf)["cls"]
        if cls is None:
            if det is None:
                det = load_model(det_run, fine=True)
            cls = D.predict_dev(det, gray)
            if a.cache:
                np.savez_compressed(cf, cls=cls)
        t0 = tick("detector", t0)
        K = 32
        staff = cls == 1
        sp = D.refine_sp(staff, staffspace.estimate(gray)[0] or 20.0)
        found = D.find_staves(staff, sp)
        # every bar to the found staff nearest to its notes
        placed = defaultdict(list)            # staff index -> bars
        n_placed = 0
        empty = empties.get(page["image"], [])
        for b in page["bars"] + empty:
            pts = [(n["x"], n["y"]) for n in b["notes"]
                   if not n.get("rest") and n.get("x") is not None] or \
                  [(n["x"], n["y"]) for n in b["notes"] if n.get("x") is not None]
            if not pts or not found:
                continue
            x = float(np.median([p[0] for p in pts]))
            y = float(np.median([p[1] for p in pts]))
            d = [abs(staff_y(st, x) - y) if st[0] - 2 * sp <= x <= st[1] + 2 * sp
                 else float("inf") for st in found]
            k = int(np.argmin(d))
            if d[k] <= NEAR * sp:
                placed[k].append(b)
                n_placed += 1
        placed_staves = 0
        for k in sorted(placed):
            bars = placed[k]
            # one staff of the reading per found staff: the most frequent among the
            # bars with notes (a bar of rests is placed by its rest, less surely)
            voters = [b for b in bars if any(not n.get("rest") for n in b["notes"])] or bars
            owner = Counter(b["id"].rsplit("/", 1)[0] for b in voters).most_common(1)[0][0]
            mine = {int(b["id"].rsplit("/b", 1)[1]): b for b in bars
                    if b["id"].rsplit("/", 1)[0] == owner}
            first = mine[min(mine)]
            clef = CLEF.get(first["clef"])
            part = owner.split("/")[0]
            if clef is None and a.clef == "reading" and part not in told:
                continue
            lens = {usual[part]} if usual.get(part) else None
            maps, grey = D.strip(cls, gray, found[k], sp, K=K)
            xin = strip_input(maps, grey, mode_in)[:, :, :D.MAX_W]
            t0 = tick("staves", t0)
            if n_dec != a.threads:
                torch.set_num_threads(n_dec)
            r = read_strip(model, xin, "cpu", prefix=prefix)
            t0 = tick("read", t0)
            if lens:
                repair_fill(model, r, lens)
            t0 = tick("repair", t0)
            if n_dec != a.threads:
                torch.set_num_threads(a.threads)
            own_clef, own_key, rb = staff_bars(r)
            staves.append({"part": part, "clef": clef, "own_clef": own_clef if own_clef
                           in T.CLEF_BOTTOM else None, "own_key": own_key, "rb": rb,
                           "mine": mine, "lens": lens, "page": len(pages)})
            placed_staves += 1
        entry = {"image": page["image"], "staves_found": len(found),
                 "staves_used": placed_staves, "bars": len(page["bars"]) + len(empty),
                 "bars_placed": n_placed, "bars_aligned": 0}
        homr = layout_staves(os.path.splitext(img)[0] + ".layout.json")
        if homr is not None:
            missing, extra = match_staves(found, homr, sp, set(placed))
            entry.update({"staves_layout": len(homr), "missing": missing, "extra": extra})
        pages.append(entry)
        print(f"{page['image']}: {len(found)} staves found, {placed_staves} read",
              flush=True)
    # the key: the one the reader reads most often on the part's staves (one misread
    # signature does not decide; homr misreads some), the reading's with --key reading
    # The clef likewise: the one the reader reads most often on the part's staves, so
    # that a clef the reading got wrong is not copied (homr reads C clefs badly) and one
    # the reader misread on one staff does not count
    keys_of, clefs_of = defaultdict(Counter), defaultdict(Counter)
    for st in staves:
        if st["own_key"] is not None:
            keys_of[st["part"]][st["own_key"]] += 1
        if st["own_clef"] is not None:
            clefs_of[st["part"]][st["own_clef"]] += 1
    for st in staves:
        mine, rb, lens = st["mine"], st["rb"], st["lens"]
        first = mine[min(mine)]
        if a.key.lstrip("-").isdigit():
            key = int(a.key)
        elif a.key == "own" and keys_of[st["part"]]:
            key = keys_of[st["part"]].most_common(1)[0][0]
        else:
            key = first["key"]
        if st["part"] in told:
            clef = told[st["part"]]           # the manifest's clef for the part
        elif a.clef == "own" and clefs_of[st["part"]]:
            clef = clefs_of[st["part"]].most_common(1)[0][0]
        else:
            clef = st["clef"]
        if clef is None:
            continue                      # a clef the reader cannot write
        mm, _tied = T.to_voices([x[0] for x in rb], clef, key)
        numbers = list(range(min(mine), max(mine) + 1))
        template = [homr_bar(mine[n]["notes"])[0] if n in mine else ("R",)
                    for n in numbers]
        # an octave clef (tenor: treble or treble_8) is not a misreading worth a
        # mark on every bar: the whole staff is moved by the octave that makes
        # most bars agree
        best = None
        for shift in (0, -12, 12):
            keys = [reader_keys(m, shift) for m in mm]
            idx = align(keys, template)
            same = sum(1 for tk, i in zip(template, idx)
                       if i is not None and tk != ("R",) and keys[i] == tk)
            if best is None or same > best[0]:
                best = (same, keys, idx)
        _same, rkeys, idx = best
        for n, tk, i in zip(numbers, template, idx):
            if n not in mine or i is None:
                continue
            fill = T.bar_fill(rb[i][0])
            result[mine[n]["id"]] = {
                "agrees": rkeys[i] == tk, "reading": text(rkeys[i]),
                "fill_ok": fill is None or not lens or fill in lens,
                "conf": round(float(rb[i][1]), 4)}
            pages[st["page"]]["bars_aligned"] += 1
    out = {"version": 1, "model": os.path.basename(os.path.dirname(a.model)) + "/"
           + os.path.basename(a.model), "model_sha256": sha256(a.model),
           "detector": os.path.basename(a.det), "detector_sha256": sha256(a.det),
           "detector_runtime": runtime,
           "clef": a.clef, **({"part_clefs": dict(sorted(told.items()))} if told else {}),
           "key": a.key, "bars": dict(sorted(result.items())), "pages": pages}
    tick("staves", t0)
    # the time per phase, on stderr only (the output stays byte-identical)
    print("reader_job time: " + ", ".join(
        f"{k} {w:.1f} s wall / {c:.1f} s cpu" for k, (w, c) in clock.items())
        + f"; detector {os.path.basename(det_run)}; threads {a.threads}, decode {n_dec}, OMP_WAIT_POLICY "
        f"{os.environ.get('OMP_WAIT_POLICY', '-')}", file=sys.stderr, flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
