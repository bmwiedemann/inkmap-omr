#!/usr/bin/env python3
"""E11c reader: evaluation.

  strips   cut the staff strips of the real held-out pages (movements
           1/5/12/23; NBA, BGA, bga2, Rösler, Sibley): detector (--det v5:
           N with its 32 classes; lm: the L+M ensemble) on every homr input
           page, staves found in the detector's staff mask alone
           (reader_data.find_staves).  homr is not used; its number of
           systems per page is only printed for comparison.
  synth    synthetic validation pages (index % 20 == 0): token error rate
           and bars exactly right.
  real     read every real strip, turn the bars into sounding pitches,
           align the reading with the checked bars (merge.align) and score
           bars right against what each edition prints
           (edition_truth.truth_for), next to homr on the same bars.

Pitch modes for `real` (the reader writes staff positions, the clef and key
turn them into pitches):
  own     clef and key as read on each staff (carried on when a staff shows
          none)
  run     the majority clef and key of the whole reading (one voice of one
          edition) -- no project knowledge
  given   clef from voices.py (NBA / BGA tables) and key from
          movements.json, as norm.py is given them for homr; Rösler and
          Sibley have no table and fall back to `run`
In all modes the reading is shifted by whole octaves towards the voice's
range, as norm.py does.

Metre context (models trained with it): --ctx given forces the movement's
metre (movements.json) as the first token, --ctx none forces ctx:? (the
reader does not know the metre).  --nbest N reads every staff with a beam
of N: the best reading is scored, the weight of the readings that agree
with it on a bar is that bar's confidence, and the other readings of the
bar are its alternatives.

  time     seconds per staff (encode + decode) on the real strips, for the
           CPU budget.
  job      the reader on the pages of an omrpipe job of another work,
           scored against that work's truth next to homr (see cmd_job).

Usage:
  reader_eval.py strips [--mvts 1,5,12,23] [--threads 4]
  reader_eval.py synth --model reader.pt [--n 1500]
  reader_eval.py real  --model reader.pt [--repair] [--ctx given|none]
                     [--nbest 4] [--out report.json]
  reader_eval.py time  --model reader.pt [--threads 1] [--n 60]
  reader_eval.py job   --model reader.pt --job DIR --work work.json
                     --truth truth/m01.json --key 2 --time 4/4 [--repair]
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_data as D  # noqa: E402
from .reader_model import load, strip_input  # noqa: E402

WORK = D.WORK
REAL = os.path.join(D.OUT, "real")
CLS = os.path.join(D.OUT, "real_cls")
SRCS = ["nba", "bga", "bga2", "rosler", "sibley"]
CENTER = {"S": 72, "A": 67, "T": 60, "B": 54}          # norm.py
CLEF_NAME = {"G2": "treble", "F4": "bass", "C1": "soprano", "C3": "alto",
             "C4": "tenor"}


def mdir_of(mvt):
    return WORK if mvt == 1 else os.path.join(WORK, "mvt", str(mvt))


def pages_of(mvt, src, voice):
    return sorted(glob.glob(os.path.join(
        mdir_of(mvt), "omr", "homr", src, f"{voice}-*.musicxml")))


def cmd_strips(a):
    import cv2
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from .detector import DEFAULT_MODEL, load_model
    model = load_model(D.V5_MODEL, fine=True) if a.det == "v5" \
        else load_model(DEFAULT_MODEL)
    K = model.out.out_channels
    os.makedirs(REAL, exist_ok=True)
    os.makedirs(CLS, exist_ok=True)
    meta_f = os.path.join(REAL, "pages.jsonl")
    done = set()
    if os.path.exists(meta_f):
        done = {json.loads(l)["id"] for l in open(meta_f)}
    meta = open(meta_f, "a")
    for mvt in [int(x) for x in a.mvts.split(",")]:
        for src in SRCS:
            for voice in "SATB":
                for xml in pages_of(mvt, src, voice):
                    page = os.path.basename(xml)[:-9]
                    pid = f"{mvt}-{src}-{page}"
                    if pid in done:
                        continue
                    gray = cv2.imread(xml[:-9] + ".png",
                                      cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        continue
                    t0 = time.time()
                    # the class map is kept, so a change to the staff
                    # finder does not cost another detector run
                    cf = os.path.join(CLS, pid + ".npz")
                    if os.path.exists(cf):
                        cls = np.load(cf)["cls"]
                    else:
                        cls = D.predict_dev(model, gray)
                        np.savez_compressed(cf, cls=cls)
                    from . import staffspace
                    staff = cls == 1
                    sp = D.refine_sp(staff, staffspace.estimate(gray)[0]
                                     or 20.0)
                    sts = [(s_,) + D.strip(cls, gray, s_, sp, K=K)
                           for s_ in D.find_staves(staff, sp)]
                    nsys = 1 + len(re.findall(r'new-system="yes"',
                                              open(xml).read()))
                    arrs = {}
                    for j, (_s, m, g) in enumerate(sts):
                        arrs[f"m{j}"], arrs[f"g{j}"] = m, g
                    np.savez_compressed(os.path.join(REAL, pid + ".npz"),
                                        **arrs)
                    meta.write(json.dumps({
                        "id": pid, "mvt": mvt, "src": src, "voice": voice,
                        "page": page, "sp": round(sp, 2),
                        "staves": [[int(s[0][0]), int(s[0][1]),
                                    round(s[0][4])] for s in sts],
                        "homr_systems": nsys,
                        "strip_ok": [bool(D.strip_check(s[1])[0])
                                     for s in sts],
                        "sec": round(time.time() - t0, 1)}) + "\n")
                    meta.flush()
                    print(pid, len(sts), "staves; homr", nsys, flush=True)


def bar_spans(tokens):
    """[(first token index, index of the closing barline or end)] of the
    bars that hold at least one event, parallel to the non-empty bars of
    reader_tokens.parse."""
    spans = []
    start = None
    n = len(tokens)
    for i, t in enumerate(tokens):
        if t == "<eos>":
            n = i
            break
    i0 = 0
    while i0 < n and (tokens[i0] in ("<bos>",) or tokens[i0].startswith(
            ("clef:", "key:", "time:", "ctx:"))):
        i0 += 1
    start = i0
    for i in range(i0, n):
        if tokens[i] == "|":
            spans.append((start, i))
            start = i + 1
    if start < n:
        spans.append((start, n - 1))
    return spans


def read_strip(model, x, device, amp=False, prefix=None, nbest=0):
    """One strip tensor [C, 128, W] -> dict(ids, p, alt, altp, mem, ...).
    prefix: forced first token ids (the metre context).  nbest > 1: beam
    search; the best reading is taken and r["hyps"] holds all of them as
    (ids, log probability)."""
    xs = x[None].to(device)
    w = torch.tensor([x.shape[2]], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        mem, mmask = model.encode(xs, w)
    mem = mem.float()
    r = {"mem": mem, "mmask": mmask, "prefix": list(prefix or [])}
    if nbest > 1:
        hyps = model.nbest(mem, mmask, prefix=prefix, beam=nbest)
        r["hyps"] = [(h[0], h[1]) for h in hyps]
        # the runner-up per step comes from a forced pass over the best
        ids, ps, alt, altp = model.decode(mem, mmask, prefix=hyps[0][0])
    else:
        st = {}
        ids, ps, alt, altp = model.decode(mem, mmask, prefix=prefix, state=st)
        r["state"] = st              # repair_fill resumes from it
    r.update(ids=ids, p=ps, alt=alt, altp=altp)
    return r


def bar_alternatives(r):
    """n-best readings of a staff -> per bar of the best reading
    (confidence, [(bar events, weight), ...]): the weight of a reading is
    its share of the beam's probability; confidence = the weight of the
    readings that have the same bar at that place (the bars of two readings
    are matched as sequences, so a reading with a bar more or less only
    counts against the bars it changes).  Alternatives are the bars another
    reading has in place of this one."""
    hyps = r["hyps"]
    m = max(lp for _i, lp in hyps)
    ws = [math.exp(lp - m) for _i, lp in hyps]
    tot = sum(ws)
    parsed = []
    for (ids, _lp), w in zip(hyps, ws):
        _c, _k, _t, bars = T.parse([T.VOCAB[i] for i in ids])
        parsed.append(([b for b in bars if b], w / tot))
    best = parsed[0][0]

    def sig(bar):
        return tuple((e["kind"], tuple(e.get("heads") or ()), e["voice"],
                      e["value"], e["dots"], e["tup"], e["tie"]) for e in bar)
    import difflib
    bs = [sig(b) for b in best]
    conf = [0.0] * len(best)
    alts = [dict() for _ in best]
    for bars, w in parsed:
        hs = [sig(b) for b in bars]
        sm = difflib.SequenceMatcher(None, bs, hs, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for i in range(i1, i2):
                    conf[i] += w
            elif tag == "replace" and i2 - i1 == j2 - j1:
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    k = hs[j]
                    alts[i][k] = (bars[j], alts[i].get(k, (None, 0.0))[1] + w)
    return [(c, sorted(al.values(), key=lambda x: -x[1]))
            for c, al in zip(conf, alts)]


def staff_bars(r):
    """Decoded staff -> (clef, key, [(bar events, min token prob, token
    span)]); with n-best readings (r["hyps"]) the bars carry two more
    fields: the bar's confidence over the beam and its alternatives."""
    toks = [T.VOCAB[i] for i in r["ids"]]
    clef, key, _time, bars = T.parse(toks)
    spans = bar_spans(toks)
    out = []
    bi = 0
    nb = bar_alternatives(r) if r.get("hyps") else None
    if nb is not None and r["ids"] != r["hyps"][0][0]:
        nb = None                          # repaired: the beam is stale
    j = -1
    for bar in bars:
        if not bar:
            continue
        j += 1
        # the span that holds this bar's first event
        while bi < len(spans) and spans[bi][1] < bar[0]["i"]:
            bi += 1
        if bi < len(spans):
            s, e = spans[bi]
            conf = min(r["p"][s:e + 1])
            span = (s, e)
        else:
            conf, span = 0.0, None
        if nb is not None and j < len(nb):
            out.append((bar, conf, span, nb[j][0], nb[j][1]))
        else:
            out.append((bar, conf, span, None, []))
    return clef, key, out


def _decode_for_bar(model, r, prefix, i, bad, lens, chunk=24):
    """model.decode(r["mem"], r["mmask"], prefix=prefix) for repair_fill, bit
    for bit, but cheaper (N3, 2 Dec 2026; repair was ~90 % of a farm job):
    it resumes r's decoding at step i instead of decoding the prefix again,
    and it decodes in chunks; once bar `bad` is closed (a non-empty bar
    follows it) and its fill is not valid, the rest is not decoded, since
    repair_fill rejects this candidate anyway. Returns (ids, p, alt, altp,
    state); ids are cut short only for a candidate that is rejected."""
    full = model.cfg["max_len"] - 1
    old = r.get("state")
    resume = (old, i) if old and 0 < i < len(old["ids"]) else None
    check = True
    while True:
        st = {}
        start = resume[1] if resume else 0
        end = min(full, max(start, len(prefix)) + chunk) if check else full
        out = model.decode(r["mem"], r["mmask"], prefix=prefix, state=st,
                           resume=resume, max_len=end)
        ids = out[0]
        if ids[-1] == T.EOS or len(ids) >= full:
            return (*out, st)
        _c, _k, bars = staff_bars(dict(r, ids=ids, p=out[1]))
        if len(bars) > bad + 1:                # bar `bad` is closed
            f = T.bar_fill(bars[bad][0])
            if not (f is None or f in lens):
                return (*out, st)              # rejected: no need to go on
            check = False                      # accepted: decode to the end
        resume = (st, len(ids))


def repair_fill(model, r, lens, max_try=4):
    """Bar-fill constraint as a decoding option: for every bar whose printed
    length is not a valid bar length, try the runner-up token at the bar's
    least certain steps (lowest margin first), decode on from there, and
    keep the first alternative that fills the bar.  Returns the number of
    bars changed."""
    changed = 0
    guard = 0
    k = 0
    while guard < 40:
        guard += 1
        _c, _k, bars = staff_bars(r)
        bad = None
        for j, (bar, _conf, span, *_x) in enumerate(bars):
            if j < k or span is None:
                continue
            fill = T.bar_fill(bar)
            if fill is not None and fill not in lens and \
                    0 < j < len(bars) - 1:
                bad = j
                break
        if bad is None:
            break
        bar, _conf, (s, e) = bars[bad][:3]
        steps = sorted(range(s, e + 1),
                       key=lambda i: r["p"][i] - r["altp"][i])[:max_try]
        fixed = False
        for i in steps:
            prefix = r["ids"][:i] + [r["alt"][i]]
            ids, ps, alt, altp, st = _decode_for_bar(model, r, prefix, i, bad, lens)
            r2 = dict(r, ids=ids, p=ps, alt=alt, altp=altp)
            _c2, _k2, bars2 = staff_bars(r2)
            if bad < len(bars2):
                f2 = T.bar_fill(bars2[bad][0])
                if f2 is None or f2 in lens:
                    r.update(ids=ids, p=ps, alt=alt, altp=altp, state=st)
                    fixed = True
                    changed += 1
                    break
        k = bad + 1
        if not fixed:
            continue
    return changed


def majority(vals, default):
    c = Counter(v for v in vals if v is not None)
    return c.most_common(1)[0][0] if c else default


def build_reading(staves, voice, mode, clef_given, key_given, bar_q):
    """staves: [(clef, key, [(bar, conf, span)])] in reading order ->
    (merge keys per measure, conf per measure, bars as parsed)."""
    from . import baralign as merge
    clefs = [s[0] for s in staves]
    keys = [s[1] for s in staves]
    run_clef = majority(clefs, "treble")
    run_key = majority(keys, 0)
    meas, confs, raw = [], [], []
    nbc, alts = [], []         # per measure: beam confidence, alternatives
    tied = None
    cur_clef, cur_key = run_clef, run_key
    for clef, key, bars in staves:
        if mode == "own":
            cur_clef = clef or cur_clef
            cur_key = key if key is not None else cur_key
            c, k = cur_clef, cur_key
        elif mode == "given" and clef_given:
            c, k = clef_given, key_given if key_given is not None else run_key
        else:
            c, k = run_clef, run_key
        mm, tied = T.to_measures([b[0] for b in bars], c, k, bar_q, tied)
        meas += mm
        confs += [b[1] for b in bars]
        raw += [b[0] for b in bars]
        for b in bars:
            # alternatives of the bar in the same clef and key (ties from
            # the bar before are not followed into an alternative)
            nbc.append(b[3])
            alts.append([(T.to_measures([ab], c, k, bar_q)[0][0], w)
                         for ab, w in b[4]])
    pitches = [e[1] for mm in meas for e in mm if e[1] is not None]
    shift = 0
    if pitches:
        shift = 12 * round((CENTER[voice] - statistics.median(pitches)) / 12)

    def mkey(mm):
        return merge.key([(Fraction(e[0]),
                           None if e[1] is None else e[1] + shift,
                           Fraction(e[2]), e[3], e[4], e[5]) for e in mm])
    out = [mkey(mm) for mm in meas]
    build_reading.nbest = (nbc, [[(merge.fmt(mkey(mm)), w) for mm, w in al]
                                 for al in alts])
    return out, confs, raw, (run_clef, run_key, shift)


def classify(key, truth_key):
    """Why a read bar differs from the truth (merge keys)."""
    if key is None:
        return "not_read"
    if key == ("R",) or truth_key == ("R",):
        return "rest_bar"
    ra = [(o, d, p is None) for o, p, d in key]
    rb = [(o, d, p is None) for o, p, d in truth_key]
    pa = [p for _o, p, _d in key if p is not None]
    pb = [p for _o, p, _d in truth_key if p is not None]
    if ra == rb:
        diff = [a - b for a, b in zip(pa, pb)]
        nz = [d for d in diff if d]
        if len(set(diff)) == 1:
            return "pitch_shift_all"
        if all(abs(d) == 1 for d in nz):
            return "pitch_semitone"
        return "pitch_step"
    if pa == pb:
        return "rhythm"
    if len(pa) != len(pb):
        return "note_count"
    return "pitch_and_rhythm"


def cmd_real(a):
    from . import baralign as merge
    from .baralign import fmt_to_events
    D.paths.project_modules()
    from edition_truth import load_truth, truth_for
    import voices as V
    torch.set_num_threads(a.threads)
    model, ck = load(a.model, a.device)
    mode_in = ck.get("input", "maps")
    has_ctx = model.cfg["n_vocab"] > T.N_VOCAB_V1
    movements = json.load(open(D.paths.project_file("movements.json")))
    et = load_truth()
    pages = [json.loads(l) for l in open(os.path.join(REAL, "pages.jsonl"))]
    by = defaultdict(list)
    want = {int(x) for x in a.mvts.split(",")}
    only = set(a.only.split(",")) if a.only else None
    for p in pages:
        if p["mvt"] in want and (only is None or
                                 f"{p['src']}-{p['voice']}" in only):
            by[(p["mvt"], p["src"], p["voice"])].append(p)
    S = defaultdict(Counter)       # (mode, src) -> counts
    why = defaultdict(Counter)
    conf_rows = []                 # (src, right, conf, fill_ok)
    t_read = n_read = 0
    staff_stat = Counter()
    detail = []
    for (mvt, src, voice), plist in sorted(by.items()):
        cf = os.path.join(WORK, "corpus", f"mvt-{mvt}", f"{voice}.jsonl")
        if not os.path.exists(cf):
            continue
        rows = [json.loads(l) for l in open(cf)]
        name = f"{src}-homr-{voice}"
        if not any(name in b["readings"] for b in rows):
            continue
        cfg = movements.get(str(mvt)) or {}
        num, den = (int(x) for x in cfg.get("time", "4/4").split("/"))
        bar_q = Fraction(4 * num, den)
        lens = {Fraction(x) for x in (rows[0].get("barlens") or [bar_q])}
        staves = []
        prefix = None
        if has_ctx:
            t_ = cfg.get("time", "?") if a.ctx == "given" else "?"
            prefix = [T.TOK.get(f"ctx:{t_}", T.TOK["ctx:?"])]
        for p in sorted(plist, key=lambda p: p["page"]):
            z = np.load(os.path.join(REAL, p["id"] + ".npz"))
            staff_stat[(src, len(p["staves"]) == p["homr_systems"])] += 1
            for j in range(len(p["staves"])):
                x = strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
                if x.shape[2] > D.MAX_W:
                    x = x[:, :, :D.MAX_W]
                t0 = time.time()
                r = read_strip(model, x, a.device, prefix=prefix,
                               nbest=a.nbest)
                t_read += time.time() - t0
                n_read += 1
                if a.repair:
                    S[("repair", src)]["bars_changed"] += repair_fill(
                        model, r, lens)
                staves.append(staff_bars(r))
        table = None
        if src == "nba":
            table = V.NBA_CLEF
        elif src in ("bga", "bga2"):
            table = V.BGA_CLEF
        clef_given = CLEF_NAME.get(table[voice]) if table else None
        template = []
        truths = []
        for b in rows:
            tr = truth_for(et, b, name) if b.get("checked") is not None \
                else None
            truths.append(tr)
            ev = fmt_to_events(tr if tr is not None
                               else (b.get("checked") or b.get("winner")
                                     or "R"))
            template.append(merge.key([(o, p, d, t, None, False)
                                       for o, p, d, t in (ev or [])]))
        for mode in ("own", "run", "given"):
            keys, confs, raw, info = build_reading(
                staves, voice, mode, clef_given, cfg.get("key"), bar_q)
            nbc, alts = build_reading.nbest
            idx, _cost = merge.align(keys, template)
            for b, tr, tk, i in zip(rows, truths, template, idx):
                if tr is None:
                    continue
                hname = name
                if f"{src}-homrf-{voice}" in b["readings"]:
                    hname = f"{src}-homrf-{voice}"
                hr = b["readings"].get(hname)
                h_ok = hr == tr
                k = keys[i] if i is not None else None
                r_ok = k is not None and merge.fmt(k) == tr
                s = S[(mode, src)]
                s["bars"] += 1
                s["reader"] += r_ok
                s["homr"] += h_ok
                s["homr_read"] += hr is not None
                s["both"] += r_ok and h_ok
                s["reader_only"] += r_ok and not h_ok
                s["homr_only"] += h_ok and not r_ok
                s["neither"] += (not r_ok) and (not h_ok)
                if k is not None or hr is not None:
                    # bars at least one of the two found on the page (a
                    # vocal score prints no voice staves in the ritornello)
                    s["bars_seen"] += 1
                    s["reader_seen"] += r_ok
                    s["homr_seen"] += h_ok
                if mode == "given":
                    if not r_ok:
                        why[src][classify(k, tk)] += 1
                    fill = T.bar_fill(raw[i]) if i is not None else None
                    conf_rows.append(
                        (src, bool(r_ok),
                         confs[i] if i is not None else 0.0,
                         i is not None and (fill is None or fill in lens)))
                    d = {"mvt": mvt, "src": src, "voice": voice,
                         "bar": b["bar"], "truth": tr,
                         "reader": merge.fmt(k) if k else None,
                         "homr": hr, "conf": round(
                             confs[i], 3) if i is not None else 0,
                         "fill_ok": bool(conf_rows[-1][3])}
                    if i is not None and nbc[i] is not None:
                        d["beam_conf"] = round(nbc[i], 4)
                        d["alts"] = [[f, round(w, 4)] for f, w in alts[i]]
                    detail.append(d)
            print(mvt, src, voice, mode, "clef/key/shift", info,
                  "measures", len(keys), "bars", len(rows), flush=True)
    rep = {"model": a.model, "repair": a.repair, "modes": {}, "why": {},
           "sec_per_staff_cpu": round(t_read / max(1, n_read), 3),
           "staves_read": n_read,
           "pages_staff_count_equals_homr": {
               s: [staff_stat[(s, True)], staff_stat[(s, True)]
                   + staff_stat[(s, False)]] for s in SRCS}}
    print("\nbars right vs the per-edition truth (reader | homr), "
          "reader-only / homr-only / neither")
    for mode in ("own", "run", "given"):
        tot = Counter()
        for src in SRCS:
            s = S[(mode, src)]
            if not s["bars"]:
                continue
            tot.update(s)
            rep["modes"].setdefault(mode, {})[src] = dict(s)
            print(f"  {mode:5s} {src:7s} bars {s['bars']:5d}  reader "
                  f"{s['reader'] / s['bars']:.3f}  homr "
                  f"{s['homr'] / s['bars']:.3f}  "
                  f"{s['reader_only']} / {s['homr_only']} / {s['neither']}")
        if tot["bars"]:
            rep["modes"][mode]["all"] = dict(tot)
            print(f"  {mode:5s} all     bars {tot['bars']:5d}  reader "
                  f"{tot['reader'] / tot['bars']:.3f}  homr "
                  f"{tot['homr'] / tot['bars']:.3f}  "
                  f"{tot['reader_only']} / {tot['homr_only']} / "
                  f"{tot['neither']}")
    print("\nthe same on the bars at least one of the two read:")
    for mode in ("own", "run", "given"):
        for src in SRCS + ["all"]:
            s = rep["modes"].get(mode, {}).get(src)
            if s and s.get("bars_seen"):
                print(f"  {mode:5s} {src:7s} bars {s['bars_seen']:5d}  reader "
                      f"{s['reader_seen'] / s['bars_seen']:.3f}  homr "
                      f"{s['homr_seen'] / s['bars_seen']:.3f}")
    print("\nwhy reader bars are wrong (mode given):")
    for src in SRCS:
        if why[src]:
            rep["why"][src] = dict(why[src])
            print(f"  {src:7s}", dict(why[src].most_common()))
    print("\nreview marks (mode given): wrong bars marked / correct bars "
          "marked")
    rep["review"] = {}
    for label, f in (("min token prob < 0.5", lambda r: r[2] < 0.5),
                     ("min token prob < 0.8", lambda r: r[2] < 0.8),
                     ("min token prob < 0.95", lambda r: r[2] < 0.95),
                     ("bar fill wrong", lambda r: not r[3]),
                     ("prob < 0.8 or fill wrong",
                      lambda r: r[2] < 0.8 or not r[3])):
        wrong = [r for r in conf_rows if not r[1]]
        right = [r for r in conf_rows if r[1]]
        wm = sum(1 for r in wrong if f(r))
        rm = sum(1 for r in right if f(r))
        rep["review"][label] = [wm, len(wrong), rm, len(right)]
        print(f"  {label:26s} {wm}/{len(wrong)} = "
              f"{wm / max(1, len(wrong)):.2f}   {rm}/{len(right)} = "
              f"{rm / max(1, len(right)):.3f}")
    rep["pair"] = pair_stats(detail)
    rep["ctx"] = a.ctx if has_ctx else None
    rep["nbest"] = a.nbest
    if a.nbest > 1:
        rep["beam"] = beam_stats(detail)
    print(f"\nCPU time per staff (encode + decode, {a.threads} threads): "
          f"{rep['sec_per_staff_cpu']} s over {n_read} staves")
    print("pages where the mask staff count equals homr's systems:",
          rep["pages_staff_count_equals_homr"])
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
        with open(a.out[:-5] + "_bars.jsonl", "w") as f:
            for d in detail:
                f.write(json.dumps(d) + "\n")


def pair_stats(detail, srcs=None):
    """Reader and homr as a pair, on the bars homr read (mode given): bars
    where the two differ are marked for review.  Per edition and overall:
    homr's wrong bars marked, its right bars marked, wrong bars among the
    agreed ones, bars where both are wrong with the SAME reading, bars the
    reader has right where homr is wrong."""
    out = {}
    print("\nreader and homr as a pair (bars homr read): homr-wrong marked"
          " / homr-right marked / wrong among agreed / both wrong the same"
          " way / reader right where homr wrong")
    for src in list(srcs or SRCS) + ["all"]:
        rows = [d for d in detail if d["homr"] is not None and
                (src == "all" or d["src"] == src)]
        if not rows:
            continue
        hw = [d for d in rows if d["homr"] != d["truth"]]
        hr = [d for d in rows if d["homr"] == d["truth"]]
        agreed = [d for d in rows if d["reader"] == d["homr"]]
        st = {"bars": len(rows), "homr_wrong": len(hw),
              "homr_wrong_marked": sum(d["reader"] != d["homr"] for d in hw),
              "homr_right": len(hr),
              "homr_right_marked": sum(d["reader"] != d["homr"] for d in hr),
              "agreed": len(agreed),
              "agreed_wrong": sum(d["homr"] != d["truth"] for d in agreed),
              "reader_wrong": sum(d["reader"] != d["truth"] for d in rows),
              "reader_right_homr_wrong": sum(d["reader"] == d["truth"]
                                             for d in hw)}
        st["both_wrong"] = sum(d["reader"] != d["truth"] for d in hw)
        st["both_wrong_same"] = st["agreed_wrong"]
        out[src] = st
        print(f"  {src:7s} {st['homr_wrong_marked']}/{st['homr_wrong']}"
              f"   {st['homr_right_marked']}/{st['homr_right']} = "
              f"{st['homr_right_marked'] / max(1, st['homr_right']):.3f}"
              f"   {st['agreed_wrong']}/{st['agreed']} = "
              f"{st['agreed_wrong'] / max(1, st['agreed']):.4f}"
              f"   {st['both_wrong_same']}/{st['both_wrong']}"
              f"   {st['reader_right_homr_wrong']}/{st['homr_wrong']}")
    return out


def beam_stats(detail):
    """What the n-best readings give (bars the reader read, mode given):
    is the truth among the alternatives of a wrong bar; the beam confidence
    as a review mark."""
    rows = [d for d in detail if "beam_conf" in d]
    wrong = [d for d in rows if d["reader"] != d["truth"]]
    right = [d for d in rows if d["reader"] == d["truth"]]
    st = {"bars": len(rows), "wrong": len(wrong),
          "truth_in_alternatives": sum(
              any(f == d["truth"] for f, _w in d["alts"]) for d in wrong),
          "truth_is_first_alternative": sum(
              bool(d["alts"]) and d["alts"][0][0] == d["truth"]
              for d in wrong),
          "marks": {}}
    print(f"\nn-best: {st['wrong']} wrong bars of {st['bars']}; the truth "
          f"is among the alternatives of {st['truth_in_alternatives']}, the "
          f"first alternative of {st['truth_is_first_alternative']}")
    for th in (0.5, 0.8, 0.9, 0.95, 0.99):
        wm = sum(d["beam_conf"] < th for d in wrong)
        rm = sum(d["beam_conf"] < th for d in right)
        st["marks"][str(th)] = [wm, len(wrong), rm, len(right)]
        print(f"  beam confidence < {th}: {wm}/{len(wrong)} wrong bars, "
              f"{rm}/{len(right)} = {rm / max(1, len(right)):.3f} right bars")
    return st


def cmd_time(a):
    """Seconds per staff on the first --n real strips (sorted ids): encoder
    and decoder apart, greedy and with a beam of 4."""
    torch.set_num_threads(a.threads)
    model, ck = load(a.model, a.device)
    mode_in = ck.get("input", "maps")
    has_ctx = model.cfg["n_vocab"] > T.N_VOCAB_V1
    prefix = [T.TOK["ctx:?"]] if has_ctx else None
    pages = sorted((json.loads(l) for l in open(os.path.join(
        REAL, "pages.jsonl"))), key=lambda p: p["id"])
    xs = []
    for p in pages[::max(1, len(pages) // 20)]:
        z = np.load(os.path.join(REAL, p["id"] + ".npz"))
        for j in range(len(p["staves"])):
            xs.append(strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
                      [:, :, :D.MAX_W])
    xs = xs[:a.n]
    te = td = tb = 0.0
    ntok = 0
    with torch.no_grad():
        for rep_ in range(2):              # the first round warms up
            te = td = tb = 0.0
            ntok = 0
            for x in xs:
                t0 = time.perf_counter()
                mem, mmask = model.encode(
                    x[None], torch.tensor([x.shape[2]]))
                t1 = time.perf_counter()
                ids = model.decode(mem, mmask, prefix=prefix)[0]
                t2 = time.perf_counter()
                model.nbest(mem, mmask, prefix=prefix, beam=4)
                t3 = time.perf_counter()
                te += t1 - t0
                td += t2 - t1
                tb += t3 - t2
                ntok += len(ids)
    n = len(xs)
    res = {"threads": a.threads, "staves": n,
           "strip_px_mean": round(sum(x.shape[2] for x in xs) / n),
           "tokens_per_staff": round(ntok / n, 1),
           "encode_s": round(te / n, 4), "decode_greedy_s": round(td / n, 4),
           "decode_ms_per_token": round(1000 * td / ntok, 2),
           "decode_beam4_s": round(tb / n, 4),
           "staff_s_greedy": round((te + td) / n, 4),
           "staff_s_beam4": round((te + tb) / n, 4),
           "core_s_greedy": round(a.threads * (te + td) / n, 4),
           "core_s_beam4": round(a.threads * (te + tb) / n, 4)}
    print(json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


PART_CLEF = {"G2": "treble", "G2-8": "treble_8", "F4": "bass",
             "C1": "soprano", "C3": "alto", "C4": "tenor"}
NOTE_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def notes_key(notes):
    """omrpipe bar notes ["onset:Pitch/dur", ...] -> merge key of the notes
    (no rests), ("R",) when there are none."""
    out = []
    for n in notes:
        on, rest = n.split(":")
        name, du = rest.split("/")
        m = re.match(r"([A-G])([#b]*)(-?\d+)$", name)
        midi = 12 * (int(m.group(3)) + 1) + NOTE_SEMI[m.group(1)] + \
            m.group(2).count("#") - m.group(2).count("b")
        out.append((Fraction(on), midi, Fraction(du)))
    return tuple(sorted(set(out))) if out else ("R",)


def key_text(k):
    if k is None:
        return None
    if k == ("R",):
        return "R"
    return " ".join(f"{float(o):g}:{p}/{float(d):g}" for o, p, d in k)


def align_sets(reading, template, gap=0.7):
    """idx[bar] = index in reading or None, for bars given as tuples of
    notes (two voices: no order within a bar): edit distance over the bar
    sequences, a pair costs 1 - |common notes| / |all notes|."""
    def dist(x, y):
        if x == y:
            return 0.0
        sx, sy = set(x), set(y)
        return 1.0 - len(sx & sy) / max(1, len(sx | sy))
    n, m = len(reading), len(template)
    INF = float("inf")
    Dm = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    Dm[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, arg = INF, None
            if i > 0 and j > 0:
                c = Dm[i - 1][j - 1] + dist(reading[i - 1], template[j - 1])
                if c < best:
                    best, arg = c, "M"
            if i > 0 and Dm[i - 1][j] + gap < best:
                best, arg = Dm[i - 1][j] + gap, "I"
            if j > 0 and Dm[i][j - 1] + gap < best:
                best, arg = Dm[i][j - 1] + gap, "D"
            Dm[i][j], B[i][j] = best, arg
    idx = [None] * m
    i, j = n, m
    while i > 0 or j > 0:
        if B[i][j] == "M":
            idx[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif B[i][j] == "I":
            i -= 1
        else:
            j -= 1
    return idx


def staves_by_layout(found, systems, layout, sp):
    """Which found staff is which staff of the manifest, when the page also
    holds systems the manifest skips (other pieces on the page) or staves
    homr did not see: homr's layout file gives the height of every staff of
    every system it found; the found staff nearest to it (within 2.5 staff
    spaces) is taken.  A "skip" in the manifest stands for one or more
    systems of the layout; the manifest's systems must fit the layout's in
    one way only (same number of staves each).  Returns [(found staff,
    part index)] or None when that fails or a staff has no partner."""
    lsys = layout.get("systems", [])
    sizes = [len(ls["staffs"]) for ls in lsys]
    sols = []

    def fit(i, j, acc):
        if len(sols) > 1:
            return
        if i == len(systems):
            if j == len(lsys):
                sols.append(list(acc))
            return
        if isinstance(systems[i], list):
            if j < len(lsys) and sizes[j] == len(systems[i]):
                fit(i + 1, j + 1, acc + [(i, j)])
        else:
            for k in range(j + 1, len(lsys) + 1):
                fit(i + 1, k, acc)
    fit(0, 0, [])
    if len(sols) != 1:
        return None
    out = []
    for i, j in sols[0]:
        for x, st in zip(systems[i], lsys[j]["staffs"]):
            y = float(np.mean([pt[1] for line in st["lines"] for pt in line]))
            best = min(found, key=lambda f: abs(f[4] - y), default=None)
            if best is None or abs(best[4] - y) > 2.5 * sp:
                return None
            out.append((best, x))
    return out


def cmd_job(a):
    """The reader on the pages of an omrpipe job (a work's source and
    movement, e.g. partitur/vivaldi/gloria-d/work/ricordi/m01): detector
    v5 on every page, staves from the staff mask, the staves given to the
    parts by the job's manifest ("staves": per page and system the part of
    every staff), clef from the work manifest, key and metre from the
    command line (--key own: the key the reader reads on the staves).
    Each part's bars are aligned with the truth (merge.align, as for BWV
    248) and scored next to homr's reading of the same job
    (out/work-bars.json).  A bar is its notes (onset, pitch, duration);
    ties are not compared, as in `omrpipe work score`.

    A part with "voices": 2 in the work manifest is a staff with two voices
    or chords: its bar is the set of its noteheads (a head two voices share
    counts once) and the bars are aligned with align_sets.  Pages with
    systems the manifest skips need homr's layout file to tell the staves
    apart (staves_by_layout); the reading itself never uses homr."""
    import hashlib
    import cv2
    from . import baralign as merge
    from . import staffspace
    from .detector import DEFAULT_MODEL, load_model
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    job = json.load(open(os.path.join(a.job, "job.json")))
    un = lambda v: json.loads(v) if isinstance(v, str) else v
    pages, staves = un(job["pages"]), un(job["staves"])
    work = json.load(open(a.work))
    parts = work["parts"]
    want = a.parts.split(",")
    truth = json.load(open(a.truth))
    source = a.source or os.path.basename(os.path.dirname(
        os.path.normpath(a.job)))
    variants = (truth.get("variants") or {}).get(source, {})
    homr = json.load(open(os.path.join(a.job, "out", "work-bars.json")))
    model, ck = load(a.model, a.device)
    mode_in = ck.get("input", "maps")
    has_ctx = model.cfg["n_vocab"] > T.N_VOCAB_V1
    prefix = None
    if has_ctx:
        t_ = a.time if a.ctx == "given" else "?"
        prefix = [T.TOK.get(f"ctx:{t_}", T.TOK["ctx:?"])]
    bar_q = lens = None
    if a.time != "?":
        num, den = (int(x) for x in a.time.split("/"))
        bar_q = Fraction(4 * num, den)
        lens = {bar_q}
    det = None
    cdir = os.path.join(D.OUT, "job_cls")
    os.makedirs(cdir, exist_ok=True)
    tag = "-".join(os.path.normpath(a.job).split(os.sep)[-4:])
    read = defaultdict(list)       # part -> staves in reading order
    page_stat = []
    n_read = 0
    for pg in pages:
        # a system the manifest does not use ("skip") has no staff list
        systems = staves.get(str(pg["page"]), [])
        flat = [x for system in systems
                if isinstance(system, list) for x in system]
        if not any(x is not None and parts[x]["id"] in want for x in flat):
            continue
        img = os.path.join(a.job, pg["takes"][0]["image"])
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        cf = os.path.join(cdir, f"{tag}-{a.det}-p{pg['page']:03d}.npz")
        if not os.path.exists(cf):         # or by the image's content
            h = hashlib.md5(open(img, "rb").read()).hexdigest()[:16]
            cf = os.path.join(cdir, f"{h}-{a.det}.npz")
        if os.path.exists(cf):
            cls = np.load(cf)["cls"]
        else:
            if det is None:
                det = load_model(D.V5_MODEL, fine=True) if a.det == "v5" \
                    else load_model(DEFAULT_MODEL)
            cls = D.predict_dev(det, gray)
            np.savez_compressed(cf, cls=cls)
        staff = cls == 1
        sp = D.refine_sp(staff, staffspace.estimate(gray)[0] or 20.0)
        found = D.find_staves(staff, sp)
        skips = any(not isinstance(system, list) for system in systems)
        pairs = None
        if not skips and len(found) == len(flat):
            pairs = list(zip(found, flat))
        else:
            lf = os.path.join(a.job, pg["takes"][0].get("layout") or "-")
            if os.path.exists(lf):
                pairs = staves_by_layout(found, systems,
                                         json.load(open(lf)), sp)
        ok = pairs is not None
        page_stat.append({"page": pg["page"], "staves_found": len(found),
                          "staves_manifest": len(flat),
                          "other_systems": skips, "used": ok})
        print(f"page {pg['page']}: {len(found)} staves found, manifest "
              f"{len(flat)}" + (" + skipped systems" if skips else "")
              + ("" if ok else "  -> not used"), flush=True)
        if not ok:
            continue
        for st, x in pairs:
            if x is None or parts[x]["id"] not in want:
                continue
            maps, grey = D.strip(cls, gray, st, sp,
                                 K=32 if a.det == "v5" else 17)
            xin = strip_input(maps, grey, mode_in)[:, :, :D.MAX_W]
            r = read_strip(model, xin, a.device, prefix=prefix,
                           nbest=a.nbest)
            n_read += 1
            if a.repair and lens:
                repair_fill(model, r, lens)
            read[parts[x]["id"]].append(staff_bars(r))
    detail = []
    for pid in want:
        part = next(q for q in parts if q["id"] == pid)
        clef = PART_CLEF[part["clef"]]
        two = part.get("voices", 1) > 1
        key = majority([k for _c, k, _b in read[pid]], 0) \
            if a.key == "own" else int(a.key)
        meas, raw, confs = [], [], []
        tied = None
        for _c, _k, bars in read[pid]:
            if two:
                mm, tied = T.to_voices([b[0] for b in bars], clef, key,
                                       bar_q, tied)
            else:
                mm, tied = T.to_measures([b[0] for b in bars], clef, key,
                                         bar_q, tied)
            meas += mm
            raw += [b[0] for b in bars]
            confs += [b[3] if b[3] is not None else b[1] for b in bars]
        pitches = [e[1] for mm in meas for e in mm if e[1] is not None]
        shift = 0
        if pitches and pid in CENTER:
            shift = 12 * round((CENTER[pid] - statistics.median(pitches))
                               / 12)
        keys = []
        for mm in meas:
            k = tuple(sorted({(Fraction(e[0]), e[1] + shift, Fraction(e[2]))
                              for e in mm if e[1] is not None}))
            keys.append(k or ("R",))
        tb = truth["parts"][pid]
        hb = {b["bar"]: b for b in homr.get(pid, [])}
        # all bars of the movement are the template; "shown" (from homr's
        # job) says whether the source prints the part's staff in that bar
        # on a page the job used
        template = []
        for b in tb:
            v = variants.get(pid, {}).get(str(b["bar"]))
            template.append(notes_key(v["notes"] if v else b["notes"]))
        idx = align_sets(keys, template) if two \
            else merge.align(keys, template)[0]
        for b, tk, i in zip(tb, template, idx):
            h = hb.get(b["bar"])
            if h is not None and not h.get("shown", True):
                h = None
            fill = T.bar_fill(raw[i]) if i is not None else None
            detail.append({
                "src": source, "part": pid, "bar": b["bar"],
                "truth": key_text(tk),
                "reader": key_text(keys[i]) if i is not None else None,
                "homr": key_text(notes_key(h["notes"])) if h else None,
                "homr_marked": bool(h and h.get("risk", 0) and
                                    h.get("marks")),
                "notes": tk != ("R",), "shown": h is not None,
                "conf": round(confs[i], 4) if i is not None else 0.0,
                "fill_ok": i is not None and (fill is None or not lens
                                              or fill in lens)})
        print(pid, "clef", clef, "key", key, "octave shift", shift,
              "measures read",
              len(keys), "bars", len(tb), flush=True)
    rep = {"model": a.model, "job": a.job, "source": source,
           "ctx": a.ctx if has_ctx else None, "repair": a.repair,
           "nbest": a.nbest, "pages": page_stat, "staves_read": n_read}
    for name, rows in (("bars_with_notes", [d for d in detail
                                            if d["notes"]]),
                       ("bars_shown", [d for d in detail if d["shown"]]),
                       ("bars_shown_with_notes",
                        [d for d in detail if d["shown"] and d["notes"]])):
        n = len(rows)
        st = {"bars": n,
              "reader_right": sum(d["reader"] == d["truth"] for d in rows),
              "homr_right": sum(d["homr"] == d["truth"] for d in rows),
              "one_right": sum(d["reader"] == d["truth"] or
                               d["homr"] == d["truth"] for d in rows)}
        rep[name] = st
        print(f"{name}: {n}; reader right {st['reader_right']}, homr right "
              f"{st['homr_right']}, one of the two {st['one_right']}")
    rep["pair"] = pair_stats(detail, [source])
    wrong = [d for d in detail if d["reader"] != d["truth"]]
    right = [d for d in detail if d["reader"] == d["truth"]]
    rep["own_marks"] = {}
    for label, f in (("conf < 0.8", lambda d: d["conf"] < 0.8),
                     ("conf < 0.95", lambda d: d["conf"] < 0.95),
                     ("bar fill wrong", lambda d: not d["fill_ok"])):
        rep["own_marks"][label] = [sum(map(f, wrong)), len(wrong),
                                   sum(map(f, right)), len(right)]
        print(f"  reader's own mark, {label}: {sum(map(f, wrong))}/"
              f"{len(wrong)} wrong, {sum(map(f, right))}/{len(right)} right")
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
        with open(a.out[:-5] + "_bars.jsonl", "w") as f:
            for d in detail:
                f.write(json.dumps(d) + "\n")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def split_bars(ids):
    out, cur = [], []
    for t in ids:
        if t in (T.BOS, T.EOS, T.PAD):
            continue
        cur.append(t)
        if t == T.TOK["|"]:
            out.append(tuple(cur))
            cur = []
    if cur:
        out.append(tuple(cur))
    return out


def cmd_synth(a):
    from .reader_train import load_index, Strips, collate, has_ctx
    torch.set_num_threads(a.threads)
    model, ck = load(a.model, a.device)
    mode = ck.get("input", "maps")
    items = load_index(a.data or D.OUT, 320)
    val = [i for i, it in enumerate(items) if it[2] % 20 == 0]
    val = sorted(val, key=lambda k: items[k][5])
    if a.n and len(val) > a.n:
        val = val[::len(val) // a.n][:a.n]
        val = sorted(val, key=lambda k: items[k][5])
    ds = Strips(items, mode, augment=False)
    st = defaultdict(Counter)
    amp = a.device.startswith("cuda")
    for i in range(0, len(val), a.batch):
        part = val[i:i + a.batch]
        xs, widths, ts, tin = collate([ds[k] for k in part], mode)
        pre = None
        if has_ctx(ts):
            pre = tin[:, 1:2].to(a.device)
            if a.ctx == "none":
                pre = torch.full_like(pre, T.TOK["ctx:?"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            ids, _p = model.greedy_batch(xs.to(a.device),
                                         widths.to(a.device), max_len=330,
                                         prefix=pre)
        for k, hyp, ref in zip(part, ids.tolist(), ts.tolist()):
            hyp = [t for t in hyp if t not in (T.PAD, T.EOS)]
            ref = [t for t in ref if t not in (T.PAD, T.EOS, T.BOS)]
            src = "bwv" if items[k][3].startswith("bwv") else items[k][3]
            hb, rb = split_bars(hyp), split_bars(ref)
            # header tokens ride on the first bar: compare bars as multisets
            # in order when the counts agree, else by longest matching
            import difflib
            sm = difflib.SequenceMatcher(None, hb, rb, autojunk=False)
            ok = sum(bl.size for bl in sm.get_matching_blocks())
            for g in (src, "all"):
                s = st[g]
                s["staves"] += 1
                s["staff_exact"] += hyp == ref
                s["tok_err"] += edit_distance(hyp, ref)
                s["tok"] += len(ref)
                s["bars"] += len(rb)
                s["bars_ok"] += ok
    print("synthetic validation (pages % 20 == 0):")
    rep = {}
    for g in ("random", "bwv", "two", "all"):
        s = st[g]
        if s["staves"]:
            rep[g] = {"staves": s["staves"],
                      "token_error_rate": s["tok_err"] / s["tok"],
                      "bars_exact": s["bars_ok"] / s["bars"],
                      "staves_exact": s["staff_exact"] / s["staves"]}
            print(f"  {g:6s} staves {s['staves']:5d}  token error rate "
                  f"{s['tok_err'] / s['tok']:.4f}  bars exact "
                  f"{s['bars_ok'] / s['bars']:.4f}  staves exact "
                  f"{s['staff_exact'] / s['staves']:.3f}")
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["strips", "synth", "real", "time",
                                    "job"])
    ap.add_argument("--job", help="job: omrpipe job directory")
    ap.add_argument("--work", help="job: work.json of the work")
    ap.add_argument("--truth", help="job: truth/mNN.json")
    ap.add_argument("--source", default=None)
    ap.add_argument("--parts", default="S,A,T,B")
    ap.add_argument("--key", default="0",
                    help="job: key signature (sharps; own: as read)")
    ap.add_argument("--time", default="4/4",
                    help="job: metre (?: not known)")

    ap.add_argument("--det", default="v5", choices=["v5", "lm"],
                    help="detector of the strips: v5 (32 classes) or L+M "
                    "(17, for the prototype reader)")
    ap.add_argument("--ctx", default="given", choices=["given", "none"])
    ap.add_argument("--nbest", type=int, default=0)
    ap.add_argument("--model")
    ap.add_argument("--mvts", default="1,5,12,23")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--data", default=None)
    ap.add_argument("--repair", action="store_true",
                    help="bar-fill constrained re-decoding")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None,
                    help="real: only these src-voice pairs, e.g. nba-S,bga-T")
    a = ap.parse_args()
    {"strips": cmd_strips, "synth": cmd_synth, "real": cmd_real,
     "time": cmd_time, "job": cmd_job}[a.cmd](a)


if __name__ == "__main__":
    main()
