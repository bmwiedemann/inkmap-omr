#!/usr/bin/env python3
"""E11c reader: real staves of an omrpipe job as fine-tune data (the
per-document adaptation of plan item E15, e.g. one movement of the Vivaldi
Ricordi scan, partitur/vivaldi/gloria-d/work/ricordi/m01).

  labels   detector v5 on the job's pages (class maps cached as
           reader_eval.py job does), staves given to the parts by the job's
           manifest, a free reading of every staff (metre given as the ctx
           token), its bars aligned with the truth of the movement, then
           token labels by truth-constrained decoding (reader_real.Auto and
           reader_real.constrained) for the label sets
             truth  the movement's truth (with the source's variants)
             homr1  homr's reading of the job where the checker raised no
                    flag other than e11.unsure (on the vocal score it is on
                    two bars of three and says little); the one-source gold
             hall   homr's reading of every bar
           The rows have the format of reader_real.py labels, so
           reader_finetune.py trains on them unchanged (--real OUT --src
           SOURCE --gold homr1|truth|hall; "scan" = homr1 here).

Only one-voice parts (the choir of a vocal score); a bar the automaton
cannot write (a breve, a chord) is left to the reader (weight 0).

  labels2  staves with two voices or chords (parts with "voices": 2, e.g.
           the Taize songbook photos): the labels are written straight from
           the truth's notes, without constrained decoding (the automaton
           knows one voice only).  Per onset: heads that start and end
           together while both voices are free form one chord on one stem
           (no voice mark), otherwise the upper head goes to voice 1 and the
           lower to voice 2 (a single head to the voice that is free, the
           upper one when both are); gaps of a voice are rests, gaps of
           both at once one shared rest.  Printed accidentals by the modern
           rule (reader_data.set_accidentals2).  The print may differ (a chord
           printed as two stems, a rest not printed), so these labels are
           approximate: bars are trained on only where --agree says that
           the reading of the photo by another engine equals the truth
           (gold set "agree"), the rest is context.

Usage:
  reader_jobreal.py labels2 --job DIR --work work.json --truth truth.json
      --model reader.pt --out DIR --mvt N --time 4/4 --key K
      --parts upper,lower --agree rows.json [--source NAME]
  reader_jobreal.py labels --job DIR --work work.json --truth truth.json
      --model reader.pt --out DIR --mvt 1 --time 4/4 --key 2
      [--parts S,A,T,B] [--source NAME] [--threads 4]
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402


def notes_target(notes, bar_q):
    """omrpipe bar notes ["onset:Pitch/dur", ...] -> merge key WITH the
    rests between and after the notes (what the automaton needs: events
    from onset 0 to the end of the bar), or None if notes overlap."""
    from . import reader_eval as E
    k = E.notes_key(notes)
    if k == ("R",):
        return ("R",)
    out, on = [], Fraction(0)
    for o, p, d in k:
        if o < on:
            return None                    # a chord or overlapping notes
        if o > on:
            out.append((on, None, o - on))
        out.append((o, p, d))
        on = o + d
    if bar_q is not None and on < bar_q:
        out.append((on, None, bar_q - on))
    return tuple(out)


def cmd_labels(a):
    import cv2
    import torch
    from . import baralign as merge
    from . import staffspace
    from . import reader_data as D
    from . import reader_eval as E
    from . import reader_real as R
    from .detector import load_model
    from .reader_model import load, strip_input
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
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    prefix = None
    if model.cfg["n_vocab"] > T.N_VOCAB_V1:
        prefix = [T.TOK.get(f"ctx:{a.time}", T.TOK["ctx:?"])]
    num, den = (int(x) for x in a.time.split("/"))
    bar_q = Fraction(4 * num, den)
    key = int(a.key)
    det = None
    cdir = os.path.join(D.OUT, "job_cls")
    os.makedirs(cdir, exist_ok=True)
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    tag = "-".join(os.path.normpath(a.job).split(os.sep)[-4:])
    read = {p: [] for p in want}   # part -> [(pid, j, staff_bars)]
    stat = Counter()
    for pg in pages:
        systems = staves.get(str(pg["page"]), [])
        flat = [x for system in systems
                if isinstance(system, list) for x in system]
        if not any(x is not None and parts[x]["id"] in want for x in flat):
            continue
        img = os.path.join(a.job, pg["takes"][0]["image"])
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        cf = os.path.join(cdir, f"{tag}-v5-p{pg['page']:03d}.npz")
        if not os.path.exists(cf):
            h = hashlib.md5(open(img, "rb").read()).hexdigest()[:16]
            cf = os.path.join(cdir, f"{h}-v5.npz")
        if os.path.exists(cf):
            cls = np.load(cf)["cls"]
        else:
            if det is None:
                det = load_model(D.V5_MODEL, fine=True)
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
                pairs = E.staves_by_layout(found, systems,
                                           json.load(open(lf)), sp)
        if pairs is None:
            stat["pages_not_used"] += 1
            continue
        pid = f"{source}-m{a.mvt:02d}-p{pg['page']:03d}"
        arrs, j = {}, 0
        for st, x in pairs:
            if x is None or parts[x]["id"] not in want:
                continue
            maps, grey = D.strip(cls, gray, st, sp, K=32)
            arrs[f"m{j}"], arrs[f"g{j}"] = maps, grey
            xin = strip_input(maps, grey, mode_in)[:, :, :D.MAX_W]
            r = E.read_strip(model, xin, "cpu", prefix=prefix)
            read[parts[x]["id"]].append((pid, j, E.staff_bars(r),
                                         bool(D.strip_check(maps)[0])))
            j += 1
        np.savez_compressed(os.path.join(a.out, "strips", pid + ".npz"),
                            **arrs)
        stat["pages"] += 1
    out = open(os.path.join(a.out, f"labels-{source}-m{a.mvt:02d}of1.jsonl"),
               "w")
    for pid_ in want:
        part = next(q for q in parts if q["id"] == pid_)
        if part.get("voices", 1) > 1:
            continue
        clef = E.PART_CLEF[part["clef"]]
        meas, staff_of, tied = [], [], None
        for si, (_p, _j, (_c, _k, bars), _ok) in enumerate(read[pid_]):
            mm, tied = T.to_measures([b[0] for b in bars], clef, key,
                                     bar_q, tied)
            meas += mm
            staff_of += [si] * len(mm)
        pitches = [e[1] for mm in meas for e in mm if e[1] is not None]
        shift = 0
        if pitches and pid_ in E.CENTER:
            shift = 12 * round((E.CENTER[pid_] - statistics.median(pitches))
                               / 12)
        keys = []
        for mm in meas:
            k = tuple(sorted({(Fraction(e[0]), e[1] + shift, Fraction(e[2]))
                              for e in mm if e[1] is not None}))
            keys.append(k or ("R",))
        tb = truth["parts"][pid_]
        hb = {b["bar"]: b for b in homr.get(pid_, [])}
        tnotes, template = [], []
        for b in tb:
            v = variants.get(pid_, {}).get(str(b["bar"]))
            tnotes.append(v["notes"] if v else b["notes"])
            template.append(E.notes_key(tnotes[-1]))
        idx = merge.align(keys, template)[0]
        rng_ = {}
        for bi, mi in enumerate(idx):
            if mi is None:
                continue
            si = staff_of[mi]
            lo, hi = rng_.get(si, (bi, bi))
            rng_[si] = (min(lo, bi), max(hi, bi))
        order = sorted(rng_)
        okst = {si: True for si in order}
        for x, si in enumerate(order):
            lo, hi = rng_[si]
            prev_hi = rng_[order[x - 1]][1] if x else -1
            if lo != prev_hi + 1:
                okst[si] = False
                if x:
                    okst[order[x - 1]] = False
        stat["staves"] += len(read[pid_])
        for si in order:
            p_id, j, _sb, strip_ok = read[pid_][si]
            if not okst[si]:
                stat["staves_edge_unclear"] += 1
                continue
            if not strip_ok:
                stat["staves_strip_off"] += 1
                continue
            lo, hi = rng_[si]
            z = np.load(os.path.join(a.out, "strips", p_id + ".npz"))
            xin = strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
            if xin.shape[2] > D.MAX_W:
                stat["staves_too_wide"] += 1
                continue
            mem, mmask = model.encode(xin[None],
                                      torch.tensor([xin.shape[2]]))
            off = len(prefix or [])

            def decode(targets):
                tg = list(targets)
                for _try in range(4):
                    au = R.Auto(clef, key, shift, bar_q, tg)
                    res = R.constrained(model, mem, mmask, au, prefix=prefix)
                    if res is not None:
                        return res, au
                    if au.bi >= len(tg) or tg[au.bi] is None:
                        return None, au
                    tg[au.bi] = None
                return None, au

            def pack(res, au, targets):
                ids, ps, top = res
                sp_ = [(s_ + off, e_ + off) for s_, e_ in au.spans]
                return {"ids": ids, "spans": [list(x_) for x_ in sp_],
                        "forced": [au.bars[i] is not None
                                   for i in range(len(targets))],
                        "minp": [round(min(ps[s_:e_ + 1]), 5)
                                 for s_, e_ in sp_],
                        "free": [all(top[s_:e_ + 1]) for s_, e_ in sp_]}
            t_truth = [notes_target(tnotes[bi], bar_q)
                       for bi in range(lo, hi + 1)]
            res, au = decode(t_truth)
            if res is None:
                stat["staves_no_path"] += 1
                continue
            sets = {"truth": pack(res, au, t_truth)}
            bars, gold = [], []
            for bi in range(lo, hi + 1):
                h = hb.get(tb[bi]["bar"])
                if h is not None and not h.get("shown", True):
                    h = None
                hk = E.notes_key(h["notes"]) if h else None
                e11 = [m for m in ((h or {}).get("marks") or [])
                       if m.startswith("e11.") and m != "e11.unsure"]
                g = {"homr": E.key_text(hk) if hk else None,
                     "hall": h is not None,
                     "homr1": h is not None and not e11}
                gold.append((g, notes_target(h["notes"], bar_q)
                             if h else None))
                bars.append({"bar": tb[bi]["bar"],
                             "truth": E.key_text(template[bi]),
                             "homr": g["homr"], "cons": False,
                             "agree": False, "homr1": g["homr1"],
                             "hall": g["hall"], "recur": False,
                             "v1": None})
            for nm in ("homr1", "hall"):
                tg = [gt if g[nm] and gt is not None else t_truth[i]
                      for i, (g, gt) in enumerate(gold)]
                if tg != t_truth:
                    res2, au2 = decode(tg)
                    if res2 is None:
                        stat[f"staves_no_path_{nm}"] += 1
                        continue
                    sets[nm] = pack(res2, au2, tg)
            out.write(json.dumps({
                "id": p_id, "j": j, "mvt": a.mvt, "src": source,
                "voice": pid_, "width": int(xin.shape[2]), "clef": clef,
                "key": key, "shift": shift, "bars": bars, "sets": sets},
                sort_keys=True) + "\n")
            stat["staves_labelled"] += 1
            stat["bars"] += len(bars)
        print(pid_, dict(stat), flush=True)
    out.close()
    json.dump(dict(stat), open(os.path.join(
        a.out, f"labels-{source}-m{a.mvt:02d}.stat.json"), "w"),
        sort_keys=True)


def two_voice_events(bar_notes, bar_q, key):
    """Truth notes of one bar of a two-voice staff -> events (see the module
    text) or None when a duration cannot be written."""
    from . import reader_eval as E
    from . import reader_real as R
    k = E.notes_key(bar_notes)
    if k == ("R",):
        return [{"kind": "rest", "value": 1, "full": True, "voice": 0,
                 "on": Fraction(0), "dur": bar_q}]

    def val(q):
        if q == 8:
            return (0, 0, 0)               # breve
        return R.split_dur(Fraction(q))
    groups = {}
    for o, p, d in k:
        groups.setdefault(o, []).append((p, d))
    end = {1: Fraction(0), 2: Fraction(0)}
    ev = []

    def rest_to(v, on):
        if end[v] < on:
            sd = val(on - end[v])
            if sd is None:
                return False
            ev.append({"kind": "rest", "value": sd[0], "dots": sd[1],
                       "tup": 0, "voice": v, "on": end[v],
                       "dur": on - end[v]})
            end[v] = on
        return True

    def note(v, on, heads, d):
        sd = val(d)
        if sd is None:
            return False
        ev.append({"kind": "note", "value": sd[0], "dots": sd[1], "tup": 0,
                   "voice": v, "on": on, "dur": d,
                   "heads": [list(R.spell(p, key)) for p in sorted(heads)]})
        return True
    for on in sorted(groups):
        hs = sorted(groups[on], key=lambda x: -x[0])     # top first
        free = [v for v in (1, 2) if end[v] <= on]
        durs = {d for _p, d in hs}
        if len(free) == 2 and len(durs) == 1:
            if end[1] < on and end[1] == end[2]:
                sd = val(on - end[1])
                if sd is None:
                    return None
                ev.append({"kind": "rest", "value": sd[0], "dots": sd[1],
                           "tup": 0, "voice": 0, "on": end[1],
                           "dur": on - end[1]})
            elif not (rest_to(1, on) and rest_to(2, on)):
                return None
            d = hs[0][1]
            if not note(0, on, [p for p, _d in hs], d):
                return None
            end[1] = end[2] = on + d
            continue
        if len(hs) >= 2 and len(free) == 2:
            top, rest = hs[0], hs[1:]
            if not (rest_to(1, on) and note(1, on, [top[0]], top[1])):
                return None
            end[1] = on + top[1]
            d2 = {d for _p, d in rest}
            if len(d2) != 1:
                return None
            if not (rest_to(2, on) and note(2, on, [p for p, _d in rest],
                                              rest[0][1])):
                return None
            end[2] = on + rest[0][1]
            continue
        if len(hs) == 1 and free:
            v = free[0]
            if not (rest_to(v, on) and note(v, on, [hs[0][0]], hs[0][1])):
                return None
            end[v] = on + hs[0][1]
            continue
        return None                        # three voices, overlaps
    for v in (1, 2):
        if end[v] < bar_q and not rest_to(v, bar_q):
            return None
    ev.sort(key=lambda e: (e["on"], e["voice"] if e["voice"] else 0))
    return ev


def cmd_labels2(a):
    import random
    import cv2
    import torch
    from . import staffspace
    from . import reader_data as D
    from . import reader_eval as E
    from .reader_model import load, strip_input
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
    agree = {}
    for r in json.load(open(a.agree)):
        if r.get("song") == a.mvt and r.get("same") is not None:
            agree[(r["part"], r["bar"])] = bool(r["same"])
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    prefix = None
    if model.cfg["n_vocab"] > T.N_VOCAB_V1:
        prefix = [T.TOK.get(f"ctx:{a.time}", T.TOK["ctx:?"])]
    bar_q = None
    if a.time != "?":
        num, den = (int(x) for x in a.time.split("/"))
        bar_q = Fraction(4 * num, den)
    key = int(a.key)
    cdir = os.path.join(D.OUT, "job_cls")
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    read = {p: [] for p in want}
    stat = Counter()
    for pg in pages:
        systems = staves.get(str(pg["page"]), [])
        flat = [x for system in systems
                if isinstance(system, list) for x in system]
        if not any(x is not None and parts[x]["id"] in want for x in flat):
            continue
        img = os.path.join(a.job, pg["takes"][0]["image"])
        gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
        h = hashlib.md5(open(img, "rb").read()).hexdigest()[:16]
        cf = os.path.join(cdir, f"{h}-v5.npz")
        if not os.path.exists(cf):
            stat["pages_no_maps"] += 1
            continue
        cls = np.load(cf)["cls"]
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
                pairs = E.staves_by_layout(found, systems,
                                           json.load(open(lf)), sp)
        if pairs is None:
            stat["pages_not_used"] += 1
            continue
        pid = f"{source}-m{a.mvt:02d}-p{pg['page']:03d}"
        arrs, j = {}, 0
        for st, x in pairs:
            if x is None or parts[x]["id"] not in want:
                continue
            maps, grey = D.strip(cls, gray, st, sp, K=32)
            arrs[f"m{j}"], arrs[f"g{j}"] = maps, grey
            xin = strip_input(maps, grey, mode_in)[:, :, :D.MAX_W]
            r = E.read_strip(model, xin, "cpu", prefix=prefix)
            read[parts[x]["id"]].append((pid, j, E.staff_bars(r),
                                         bool(D.strip_check(maps)[0]),
                                         int(xin.shape[2])))
            j += 1
        np.savez_compressed(os.path.join(a.out, "strips", pid + ".npz"),
                            **arrs)
        stat["pages"] += 1
    out = open(os.path.join(a.out, f"labels-{source}-m{a.mvt:02d}of1.jsonl"),
               "w")
    first_staff = True
    for pid_ in want:
        part = next(q for q in parts if q["id"] == pid_)
        clef = E.PART_CLEF[part["clef"]]
        meas, staff_of, tied = [], [], None
        for si, (_p, _j, (_c, _k, bars), _ok, _w) in enumerate(read[pid_]):
            mm, tied = T.to_voices([b[0] for b in bars], clef, key, bar_q,
                                   tied)
            meas += mm
            staff_of += [si] * len(mm)
        keys = []
        for mm in meas:
            k = tuple(sorted({(Fraction(e[0]), e[1], Fraction(e[2]))
                              for e in mm if e[1] is not None}))
            keys.append(k or ("R",))
        tb = truth["parts"][pid_]
        template = [E.notes_key(b["notes"]) for b in tb]
        idx = E.align_sets(keys, template)
        rng_ = {}
        for bi, mi in enumerate(idx):
            if mi is None:
                continue
            si = staff_of[mi]
            lo, hi = rng_.get(si, (bi, bi))
            rng_[si] = (min(lo, bi), max(hi, bi))
        order = sorted(rng_)
        okst = {si: True for si in order}
        for x, si in enumerate(order):
            lo, hi = rng_[si]
            prev_hi = rng_[order[x - 1]][1] if x else -1
            if lo != prev_hi + 1:
                okst[si] = False
                if x:
                    okst[order[x - 1]] = False
        stat["staves"] += len(read[pid_])
        for si in order:
            p_id, j, _sb, strip_ok, width = read[pid_][si]
            if not okst[si]:
                stat["staves_edge_unclear"] += 1
                continue
            if not strip_ok:
                stat["staves_strip_off"] += 1
                continue
            if width > D.MAX_W:
                stat["staves_too_wide"] += 1
                continue
            lo, hi = rng_[si]
            ev, ok = [], True
            for bi in range(lo, hi + 1):
                bq = bar_q or sum((Fraction(o) + Fraction(d) for o, _p, d
                                   in template[bi][:0]), Fraction(4))
                e = two_voice_events(tb[bi]["notes"], bq, key)
                if e is None:
                    ok = False
                    break
                ev += e + [{"kind": "bar"}]
            if not ok:
                stat["staves_not_writable"] += 1
                continue
            D.set_accidentals2(ev, key, clef, False, random.Random(0))
            toks = T.staff_tokens(clef, key, a.time if si == 0 and
                                  first_staff and a.time != "?" else None,
                                  ev, ctx=a.time)
            ids = [T.TOK[t] for t in toks[1:]]          # without <bos>
            spans, start = [], None
            for i, t in enumerate(toks[1:]):
                if start is None and not (t.startswith("ctx:") or
                                          t.startswith("clef:") or
                                          t.startswith("key:") or
                                          t.startswith("time:")):
                    start = i
                if t == "|":
                    spans.append([start, i])
                    start = None
            bars = []
            for bi in range(lo, hi + 1):
                g = agree.get((pid_, tb[bi]["bar"]))
                tk = E.key_text(template[bi])
                bars.append({"bar": tb[bi]["bar"], "truth": tk,
                             "homr": tk if g else None, "cons": False,
                             "agree": bool(g), "homr1": bool(g),
                             "hall": bool(g), "recur": False, "v1": None})
            sets = {"truth": {"ids": ids, "spans": spans,
                              "forced": [True] * len(spans),
                              "minp": [None] * len(spans),
                              "free": [None] * len(spans)}}
            out.write(json.dumps({
                "id": p_id, "j": j, "mvt": a.mvt, "src": source,
                "voice": pid_, "width": width, "clef": clef, "key": key,
                "shift": 0, "bars": bars, "sets": sets},
                sort_keys=True) + "\n")
            stat["staves_labelled"] += 1
            stat["bars"] += len(bars)
            stat["bars_agree"] += sum(b["agree"] for b in bars)
        first_staff = False
        print(pid_, dict(stat), flush=True)
    out.close()
    json.dump(dict(stat), open(os.path.join(
        a.out, f"labels-{source}-m{a.mvt:02d}.stat.json"), "w"),
        sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "labels2"])
    ap.add_argument("--job", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mvt", type=int, required=True)
    ap.add_argument("--time", required=True)
    ap.add_argument("--key", default="2")
    ap.add_argument("--parts", default="S,A,T,B")
    ap.add_argument("--source", default=None)
    ap.add_argument("--agree", default=None,
                    help="labels2: rows with song, part, bar, same")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cmd_labels2(a) if a.cmd == "labels2" else cmd_labels(a)


if __name__ == "__main__":
    main()
