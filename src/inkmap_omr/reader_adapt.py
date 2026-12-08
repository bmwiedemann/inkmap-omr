#!/usr/bin/env python3
"""E11c reader: per-document adaptation without a truth (plan item E15).

The map reader is fine-tuned on bars of the document itself whose labels
come from homr's reading where nothing speaks against it.  No truth is used
for training; a truth, when given, only counts how many labels are wrong.

  labels  per omrpipe job of a work (work/SOURCE/mNN, after assemble,
          checker and `work bars`): detector class maps of every page
          (cached by image hash), staves given to the parts by the job's
          system layout (as reader_jobreal.py labels), a free reading of every
          staff, aligned with homr's bars of the part, then token labels by
          constrained decoding (reader_real.Auto): a bar is a label ("gold",
          set homr1) when homr read it, it is shown, the checker raised no
          flag on it other than e11.unsure, review gave it no
          attr.clef_differs (the clef in force is the manifest's), and homr's
          notes fill the bar; every other bar is decoded freely (the
          reader's own reading is its context, weight 0).  One-voice parts
          only; a bar the automaton cannot write (a chord, a breve) is left
          free.  Rows have the format of reader_real.py labels.  --label truth
          (reader v4, sources with a truth): the truth's notes are the label
          of every bar the truth knows and homr shows, no rule (train with
          reader_finetune.py gold "truth").
  train   reader_finetune.py on those rows (gold homr1, all jobs), CPU,
          deterministic (one process, fixed threads, seeded batches), then
          provenance.json next to the model: init model, label files and
          synthetic pool with their sha256, the bars trained on per job,
          steps, threads, wall and CPU time.
  all     labels, then train.
  plan    the pipeline step (omrpipe work adapt writes PLAN, runs this as the
          farm engine e11-adapt on the source directory work/SOURCE): labels
          of every job of the plan with the gold bars the plan lists (omrpipe
          chose them: homr and the reader agree, no checker flag but
          e11.unsure, no attr.clef_differs, homr's notes fill the metre), the
          job's detector and reader; train; then the reader again on every
          job with the adapted model (reader_job.py with the job's own
          arguments from the plan and the label pass's map cache, so no
          detector pass is repeated), and the style of the source
          (reader_adapt_style.py) from the same maps.  Writes OUT/labels/*.jsonl,
          OUT/model/{reader.pt,provenance.json}, OUT/reader/mNN.json,
          OUT/style.json and OUT/done.json (what ran, its cost); strips and
          maps are removed unless --keep.

Budget: --max-bars (default 300) gold bars in a seeded order of the staves,
--steps (default 300) on --threads (default 16) CPU threads: about 15 min on
16 cores of a 32-core farm box; the label pass costs the detector pass of
the job's pages (about 25 core-s per page) plus one free reading per staff.

Usage:
  reader_adapt.py labels --job DIR [--job DIR ...] --out DIR [--work work.json]
      [--parts S,A,T,B] [--truth DIR] [--model reader.pt] [--threads 4]
  reader_adapt.py train --labels DIR --out DIR [--init reader.pt]
      [--synth DIR] [--max-bars 300] [--steps 300] [--threads 16]
  reader_adapt.py all --job DIR ... --out DIR  (labels into OUT/labels)
  reader_adapt.py plan --plan PLAN.json --out DIR [--threads 16] [FILE...]
      FILE: the files the jobs need, named only so that music-farm uploads them
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_data as D  # noqa: E402

DEFAULT_INIT = os.path.join(D.WORK, "synth", "e11c", "model_v4", "reader.pt")  # reader v4
DEFAULT_SYNTH = os.path.join(D.WORK, "synth", "e11c", "model_v3", "synth")
# the reader step's detector for scans (reader_job.py default since 30 Nov 2026)
DEFAULT_DET = os.path.join(D.WORK, "synth", "model", "unet_det_N_v9gen2.pt")
CLEF = {"G2": "treble", "G2-8": "treble_8", "F4": "bass", "C1": "soprano",
        "C3": "alto", "C4": "tenor"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


SOURCE = None             # --source: the source name where the job's directory does not say it


def map_cache(cache, img, det_sha):
    """The cache file of an image's class maps by one detector (as reader_job.py
    names them, so that the two share a cache)."""
    return os.path.join(cache, sha256(img)[:24] + "-" + det_sha[:12] + ".npz")


def load_gold_list(path):
    """{tag: {part: set of bars}} from a gold list file (omrpipe work adapt), or None."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {tag: {p: set(b) for p, b in parts.items()} for tag, parts in data.items()}


def un(v):
    return json.loads(v) if isinstance(v, str) else v


def job_context(job_dir, work_path=None):
    """(work, movement entry, source name, mvt number) of an omrpipe work job
    (work/SOURCE/mNN)."""
    job_dir = os.path.normpath(os.path.abspath(job_dir))
    mvt = int(os.path.basename(job_dir).lstrip("m"))
    source = SOURCE or os.path.basename(os.path.dirname(job_dir))
    if work_path is None:
        work_path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(job_dir))), "work.json")
    work = json.load(open(work_path))
    entry = next((m for m in work.get("movements", []) if m.get("nr") == mvt),
                 {})
    return work, entry, source, mvt


def bar_length(notes):
    """omrpipe bar notes ["onset:Pitch/dur", ...] -> end of the last note."""
    end = Fraction(0)
    for n in notes:
        on, rest = n.split(":")
        end = max(end, Fraction(on) + Fraction(rest.split("/")[1]))
    return end


def cmd_labels(a):
    import cv2
    import torch
    import merge
    from . import staffspace
    from . import reader_eval as E
    from . import reader_real as R
    from .reader_jobreal import notes_target
    from .detector import load_model
    from .reader_model import load, strip_input
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(a.threads)
    model, ck = load(a.model, "cpu")
    det_sha = sha256(a.det)
    gold_list = load_gold_list(getattr(a, "gold_list", None))
    mode_in = ck.get("input", "maps")
    det = None
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    cdir = a.cache or os.path.join(a.out, "cache")
    os.makedirs(cdir, exist_ok=True)
    summary = {}
    for job_dir in a.job:
        work, entry, source, mvt = job_context(job_dir, a.work)
        job = json.load(open(os.path.join(job_dir, "job.json")))
        pages, staves = un(job["pages"]), un(job["staves"])
        parts = work["parts"]
        want = [p["id"] for p in parts if p.get("voices", 1) == 1
                and p.get("clef") in CLEF]
        if a.parts:
            want = [p for p in a.parts.split(",") if p in want]
        homr = json.load(open(os.path.join(job_dir, "out", "work-bars.json")))
        man = json.load(open(os.path.join(job_dir, "out", "manifest.json")))
        tag = f"{source}-m{mvt:02d}"
        # metre and key: the work manifest's, else what homr reads most often
        lens = Counter(bar_length(b["notes"]) for p in want
                       for b in homr.get(p, []) if b.get("notes"))
        if entry.get("time"):
            num, den = (int(x) for x in entry["time"].split("/"))
            bar_q = Fraction(4 * num, den)
            ctx = T.TOK.get(f"ctx:{entry['time']}", T.TOK["ctx:?"])
        else:
            bar_q = lens.most_common(1)[0][0] if lens else Fraction(4)
            ctx = T.TOK["ctx:?"]
        if entry.get("key") is not None:
            key = int(entry["key"])
        else:
            keys = Counter(b.get("key") for p in man["pages"] for b in p["bars"]
                           if b.get("key") is not None)
            key = keys.most_common(1)[0][0] if keys else 0
        prefix = [ctx] if model.cfg["n_vocab"] > T.N_VOCAB_V1 else None
        truth = None
        if a.truth:
            tp = os.path.join(a.truth, f"m{mvt:02d}.{source}.json")
            if not os.path.exists(tp):
                tp = os.path.join(a.truth, f"m{mvt:02d}.json")
            if os.path.exists(tp):
                truth = json.load(open(tp))
        variants = ((truth or {}).get("variants") or {}).get(source, {})
        read = {p: [] for p in want}
        stat = Counter()
        for pg in pages:
            systems = staves.get(str(pg["page"]), [])
            flat = [x for system in systems
                    if isinstance(system, list) for x in system]
            if not any(x is not None and parts[x]["id"] in want for x in flat):
                continue
            img = os.path.join(job_dir, pg["takes"][0]["image"])
            gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
            cf = map_cache(cdir, img, det_sha)
            if os.path.exists(cf):
                cls = np.load(cf)["cls"]
            else:
                if det is None:
                    det = load_model(a.det, fine=True)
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
                lf = os.path.join(job_dir, pg["takes"][0].get("layout") or "-")
                if os.path.exists(lf):
                    pairs = E.staves_by_layout(found, systems,
                                               json.load(open(lf)), sp)
            if pairs is None:
                stat["pages_not_used"] += 1
                continue
            pid = f"{tag}-p{pg['page']:03d}"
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
        out = open(os.path.join(a.out, f"labels-{tag}of1.jsonl"), "w")
        for pid_ in want:
            part = next(q for q in parts if q["id"] == pid_)
            clef = CLEF[part["clef"]]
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
            hb = [b for b in homr.get(pid_, [])]
            template = [E.notes_key(b["notes"]) if b.get("shown", True)
                        else ("R",) for b in hb]
            tbar = {}
            if truth and pid_ in truth.get("parts", {}):
                for b in truth["parts"][pid_]:
                    v = variants.get(pid_, {}).get(str(b["bar"]))
                    tbar[b["bar"]] = v["notes"] if v else b["notes"]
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
                bars, targets = [], []
                for bi in range(lo, hi + 1):
                    h = hb[bi]
                    marks = h.get("marks") or []
                    flags = [m for m in marks if m.startswith("e11.")
                             and m != "e11.unsure"]
                    full = bool(h.get("notes")) and \
                        bar_length(h["notes"]) == bar_q
                    gold = (h.get("shown", True) and bool(h.get("notes"))
                            and not flags and "attr.clef_differs" not in marks
                            and full)
                    if gold_list is not None:   # the pipeline's choice (it saw the reader)
                        gold = gold and h["bar"] in gold_list.get(tag, {}).get(pid_, ())
                    tsrc = h.get("notes")
                    if getattr(a, "label", "rule") == "truth":
                        # reader v4: the truth is the label where it knows the
                        # bar (shown, with notes); no rule, homr not used
                        tsrc = tbar.get(h["bar"])
                        gold = bool(tsrc) and h.get("shown", True)
                    tg = notes_target(tsrc, bar_q) if gold else None
                    if gold and tg is None:
                        gold = False          # overlapping notes: a chord
                    targets.append(tg)
                    hk = E.notes_key(h["notes"]) if h.get("notes") else ("R",)
                    tn = tbar.get(h["bar"])
                    bars.append({"bar": h["bar"],
                                 "truth": E.key_text(E.notes_key(tn))
                                 if tn is not None else E.key_text(hk),
                                 "truth_known": tn is not None,
                                 "homr": E.key_text(hk), "cons": False,
                                 "agree": False, "homr1": gold,
                                 "hall": True, "recur": False, "v1": None})
                tg = list(targets)
                res = None
                for _try in range(6):
                    au = R.Auto(clef, key, shift, bar_q, tg)
                    res = R.constrained(model, mem, mmask, au, prefix=prefix)
                    if res is not None:
                        break
                    if au.bi >= len(tg) or tg[au.bi] is None:
                        break
                    tg[au.bi] = None          # this bar cannot be written
                    bars[au.bi]["homr1"] = False
                if res is None:
                    stat["staves_no_path"] += 1
                    continue
                ids, ps, top = res
                sp_ = [(s_ + off, e_ + off) for s_, e_ in au.spans]
                pack = {"ids": ids, "spans": [list(x_) for x_ in sp_],
                        "forced": [au.bars[i] is not None
                                   for i in range(len(tg))],
                        "minp": [round(min(ps[s_:e_ + 1]), 5)
                                 for s_, e_ in sp_],
                        "free": [all(top[s_:e_ + 1]) for s_, e_ in sp_]}
                out.write(json.dumps({
                    "id": p_id, "j": j, "mvt": mvt, "src": tag,
                    "voice": pid_, "width": int(xin.shape[2]), "clef": clef,
                    "key": key, "shift": shift, "bars": bars,
                    "sets": {"homr1": pack, "truth": pack}},
                    sort_keys=True) + "\n")
                stat["staves_labelled"] += 1
                stat["bars"] += len(bars)
                g = [b for b, f in zip(bars, pack["forced"]) if b["homr1"] and f]
                stat["gold_bars"] += len(g)
                stat["gold_bars_truth_known"] += sum(b["truth_known"] for b in g)
                stat["gold_bars_wrong"] += sum(b["truth_known"] and
                                               b["homr"] != b["truth"] for b in g)
            print(tag, pid_, dict(stat), flush=True)
        out.close()
        want2 = [p["id"] for p in parts if p.get("voices", 1) == 2
                 and p.get("clef") in CLEF]
        if a.parts:
            want2 = [p for p in a.parts.split(",") if p in want2]
        if want2:
            stat.update(labels_two_voices(a, job_dir, work, source, mvt, homr,
                                          want2, key, bar_q, tag, gold_list))
        summary[tag] = {"key": key, "bar_q": str(bar_q),
                        "parts": want + want2, **dict(stat)}
    json.dump(summary, open(os.path.join(a.out, "labels.stat.json"), "w"),
              indent=1, sort_keys=True)
    return summary


def gold_bar(h, bar_q):
    """homr's bar is a label: shown, notes, no checker flag but e11.unsure, no
    attr.clef_differs, and its notes end with the bar."""
    marks = h.get("marks") or []
    return (h.get("shown", True) and bool(h.get("notes"))
            and not [m for m in marks if m.startswith("e11.") and m != "e11.unsure"]
            and "attr.clef_differs" not in marks
            and bar_length(h["notes"]) == bar_q)


def labels_two_voices(a, job_dir, work, source, mvt, homr, want2, key, bar_q,
                      tag, gold_list=None):
    """Staves with two voices or chords: reader_jobreal.py labels2 with homr's
    notes as the text of every bar (context) and the gold bars of gold_bar as
    the bars trained on; the detector's maps are made here when missing."""
    import argparse as _ap
    import cv2
    from . import reader_jobreal as JR
    from .detector import load_model
    job = json.load(open(os.path.join(job_dir, "job.json")))
    pages = un(job["pages"])
    root = os.path.join(a.out, "maps2")
    cdir = os.path.join(root, "job_cls")
    os.makedirs(cdir, exist_ok=True)
    det = None
    for pg in pages:
        img = os.path.join(job_dir, pg["takes"][0]["image"])
        h = hashlib.md5(open(img, "rb").read()).hexdigest()[:16]
        cf = os.path.join(cdir, f"{h}-v5.npz")
        if os.path.exists(cf):
            continue
        cc = map_cache(a.cache or os.path.join(a.out, "cache"), img, sha256(a.det))
        if cc and os.path.exists(cc):
            cls = np.load(cc)["cls"]
        else:
            if det is None:
                det = load_model(a.det, fine=True)
            cls = D.predict_dev(det, cv2.imread(img, cv2.IMREAD_GRAYSCALE))
        np.savez_compressed(cf, cls=cls)
    truth = {"parts": {p: [{"bar": b["bar"], "notes": b.get("notes") or []}
                           for b in homr.get(p, [])] for p in want2}}
    agree = [{"song": mvt, "part": p, "bar": b["bar"],
              "same": bool(gold_bar(b, bar_q)) and (
                  gold_list is None or b["bar"] in gold_list.get(tag, {}).get(p, ()))}
             for p in want2 for b in homr.get(p, [])]
    tp = os.path.join(a.out, f"homr-{tag}.json")
    ap_ = os.path.join(a.out, f"gold-{tag}.json")
    json.dump(truth, open(tp, "w"), sort_keys=True)
    json.dump(agree, open(ap_, "w"), sort_keys=True)
    if bar_q == int(bar_q):
        time = f"{int(bar_q)}/4"
    else:
        time = f"{int(bar_q * 2)}/8"
    old = D.OUT
    D.OUT = root
    try:
        ns = _ap.Namespace(job=job_dir, work=os.path.join(os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.normpath(job_dir)))),
            "work.json") if a.work is None else a.work, truth=tp,
            model=a.model, out=a.out, mvt=mvt, time=time, key=str(key),
            parts=",".join(want2), source=source + "2", agree=ap_, threads=a.threads)
        JR.cmd_labels2(ns)
    finally:
        D.OUT = old
    st = json.load(open(os.path.join(a.out, f"labels-{source}2-m{mvt:02d}.stat.json")))
    return Counter({"two_voice_" + k: v for k, v in st.items()})


def canonical(path):
    """The model file without what differs between two identical runs (wall and
    CPU time, the output directory): the weights of a rerun on the same CPU type
    and thread count are bit-identical, so the file is then byte-identical. The
    times stay in finetune.json and provenance.json."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(ck.get("finetune") or {})
    for k in ("wall_s", "cpu_s"):
        meta.pop(k, None)
    meta["args"] = {k: v for k, v in (meta.get("args") or {}).items()
                    if k not in ("out", "real", "synth", "init")}
    ck["finetune"] = meta
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def cmd_train(a):
    from . import reader_real as R
    srcs = sorted({r["src"] for r in R.load_labels(a.labels)})
    cmd = [sys.executable, os.path.join(HERE, "reader_finetune.py"),
           "--init", a.init, "--real", a.labels, "--synth", a.synth,
           "--out", a.out, "--gold", "homr1", "--src", ",".join(srcs),
           "--steps", str(a.steps), "--threads", str(a.threads),
           "--seed", str(a.seed), "--real-n", "6", "--synth-n", "6",
           "--max-bars", str(a.max_bars), "--device", "cpu"]
    os.makedirs(a.out, exist_ok=True)
    subprocess.run(cmd, check=True)
    canonical(os.path.join(a.out, "reader.pt"))
    # which bars were trained on: the same seeded selection as reader_finetune
    from . import reader_finetune as FT
    ns = argparse.Namespace(real=a.labels, src=",".join(srcs), mvts=None,
                            seed=a.seed, max_bars=a.max_bars, gold="homr1",
                            max_tok=320, keep_recur=False)
    items, stat = FT.real_items(ns)
    used = {}
    for r, _ids, w in items:
        s = R.label_set(r, "homr1")
        for bi, b in enumerate(r["bars"]):
            lo, hi = s["spans"][bi]
            if any(w[i] for i in range(lo, hi + 1)):
                used.setdefault(r["src"], {}).setdefault(r["voice"], []).append(
                    b["bar"])
    labels = sorted(f for f in os.listdir(a.labels) if f.endswith(".jsonl"))
    meta = json.load(open(os.path.join(a.out, "finetune.json")))
    prov = {"version": 1, "procedure": "reader_adapt.py (homr1 labels: homr's "
            "bars with no checker flag but e11.unsure, no attr.clef_differs, "
            "full bars; no truth)",
            "init": a.init, "init_sha256": sha256(a.init),
            "labels": {f: sha256(os.path.join(a.labels, f)) for f in labels},
            "synth": a.synth, "steps": a.steps, "threads": a.threads,
            "seed": a.seed, "max_bars": a.max_bars, "real": stat,
            "bars_trained": {s: {v: sorted(b) for v, b in sorted(x.items())}
                             for s, x in sorted(used.items())},
            "wall_s": meta.get("wall_s"), "cpu_s": meta.get("cpu_s"),
            "model_sha256": sha256(os.path.join(a.out, "reader.pt"))}
    json.dump(prov, open(os.path.join(a.out, "provenance.json"), "w"),
              indent=1, sort_keys=True)
    print(json.dumps({k: prov[k] for k in ("real", "wall_s", "cpu_s",
                                           "model_sha256")}))


def _resolve(path, default):
    """A model path as a work manifest names it: absolute, relative to the current
    directory, or relative to the models' work directory (E11C_WORK)."""
    path = path or default
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(D.WORK, path)
    return os.path.abspath(path)


def _cpu():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime + c.ru_utime + c.ru_stime


def cmd_plan(a):
    """The pipeline step: see the module doc (plan)."""
    import shutil
    import time
    global SOURCE
    with open(a.plan, encoding="utf-8") as f:
        plan = json.load(f)
    SOURCE = plan["source"]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    threads = a.threads or 16
    cost = {"threads": threads}
    done = {"version": 1, "source": SOURCE, "adapted": False,
            "jobs": [j["dir"] for j in plan["jobs"]]}

    def finish():
        with open(os.path.join(out, "done.json"), "w", encoding="utf-8") as f:
            json.dump(done, f, indent=1, sort_keys=True)
            f.write("\n")
        with open(os.path.join(out, "cost.json"), "w", encoding="utf-8") as f:
            json.dump(cost, f, indent=1, sort_keys=True)
            f.write("\n")
        if not a.keep:
            for d in ("cache", os.path.join("labels", "strips"),
                      os.path.join("labels", "maps2"), os.path.join("labels", "cache")):
                shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    gold_path = os.path.join(out, "gold.json")
    with open(gold_path, "w", encoding="utf-8") as f:
        json.dump(plan["gold"], f, indent=1, sort_keys=True)
    det = _resolve(plan.get("detector"), DEFAULT_DET)
    init = _resolve(plan.get("reader_model"), DEFAULT_INIT)
    cache = os.path.join(out, "cache")
    ns = argparse.Namespace(
        job=[os.path.abspath(j["dir"]) for j in plan["jobs"]],
        work=os.path.abspath(plan["work"]), parts=None, truth=None, model=init,
        det=det, cache=cache, out=os.path.join(out, "labels"), threads=threads,
        gold_list=gold_path)
    t0, c0 = time.monotonic(), _cpu()
    summary = cmd_labels(ns)
    cost["labels"] = {"wall_s": round(time.monotonic() - t0), "cpu_s": round(_cpu() - c0)}
    # two-voice staves (reader_jobreal labels2) count their gold bars as bars_agree
    gold = sum(v.get("gold_bars", 0) + v.get("two_voice_bars_agree", 0)
               for v in summary.values())
    done["labels"] = summary
    done["gold_bars_labelled"] = gold
    done["detector"] = os.path.basename(det)
    done["detector_sha256"] = sha256(det)
    done["init"] = os.path.basename(os.path.dirname(init)) + "/" + os.path.basename(init)
    done["init_sha256"] = sha256(init)
    if gold < plan.get("min_gold", 0):
        done["reason"] = (f"{gold} gold bars labelled, fewer than {plan['min_gold']}: "
                          "too few to adapt to (30 bars gave little on BWV 248, 300 most)")
        finish()
        return
    t0, c0 = time.monotonic(), _cpu()
    tn = argparse.Namespace(labels=os.path.join(out, "labels"), out=os.path.join(out, "model"),
                            init=init, synth=_resolve(plan.get("synth"), DEFAULT_SYNTH),
                            steps=plan.get("steps", 300), threads=threads,
                            seed=plan.get("seed", 0), max_bars=plan.get("max_bars", 300))
    cmd_train(tn)
    cost["train"] = {"wall_s": round(time.monotonic() - t0), "cpu_s": round(_cpu() - c0)}
    model = os.path.join(out, "model", "reader.pt")
    with open(os.path.join(out, "model", "provenance.json"), encoding="utf-8") as f:
        prov = json.load(f)
    done.update({"adapted": True, "model_sha256": sha256(model), "steps": tn.steps,
                 "max_bars": tn.max_bars, "seed": tn.seed, "train_threads": threads,
                 "real": prov.get("real")})
    # the reader again on every job, with the adapted model and the job's own arguments
    t0, c0 = time.monotonic(), _cpu()
    os.makedirs(os.path.join(out, "reader"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    done["reread"] = {}
    for j in plan["jobs"]:
        args = list(j["reader_args"])
        for flag, value in (("--model", model), ("--det", det), ("--threads", str(threads)),
                            ("--out", os.path.join(out, "reader", j["dir"] + ".json")),
                            ("--cache", cache)):
            if flag in args:
                args[args.index(flag) + 1] = value
            else:
                args += [flag, value]
        rc = subprocess.run([sys.executable, "-I", os.path.join(HERE, "reader_job.py")] + args,
                            cwd=os.path.abspath(j["dir"]), env=env).returncode
        done["reread"][j["dir"]] = "ok" if rc == 0 else f"exit status {rc}"
    cost["reread"] = {"wall_s": round(time.monotonic() - t0), "cpu_s": round(_cpu() - c0)}
    # the style of the source, from the same maps
    t0, c0 = time.monotonic(), _cpu()
    try:
        from . import reader_adapt_style as S
        style = S.measure([os.path.join(os.path.abspath(j["dir"]), "out", "manifest.json")
                           for j in plan["jobs"]], det, cache, threads, 40, SOURCE)
        with open(os.path.join(out, "style.json"), "w", encoding="utf-8") as f:
            json.dump(style, f, indent=1, sort_keys=True)
            f.write("\n")
        done["style"] = "ok"
    except Exception as ex:          # the style is a record; the adaptation stands without it
        done["style"] = f"failed: {type(ex).__name__}: {ex}"
    cost["style"] = {"wall_s": round(time.monotonic() - t0), "cpu_s": round(_cpu() - c0)}
    finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "train", "all", "plan"])
    ap.add_argument("--plan", default=None, help="plan: the plan file (omrpipe work adapt)")
    ap.add_argument("--source", default=None,
                    help="the source's name (default: the directory above the job)")
    ap.add_argument("--gold-list", default=None,
                    help="labels: only these bars are gold ({tag: {part: [bar, ...]}})")
    ap.add_argument("--keep", action="store_true", help="plan: keep strips and maps")
    ap.add_argument("files", nargs="*", help="plan: files named only so that music-farm "
                                             "uploads them")
    ap.add_argument("--job", action="append", default=[])
    ap.add_argument("--work", default=None)
    ap.add_argument("--parts", default=None)
    ap.add_argument("--truth", default=None,
                    help="directory of truth files (mNN.json, mNN.SOURCE.json): "
                         "only to count wrong labels, never trained on (unless "
                         "--label truth)")
    ap.add_argument("--label", default="rule", choices=["rule", "truth"],
                    help="labels: rule (homr's bar where the gold rule holds) or "
                         "truth (the truth's bar where --truth knows it)")
    ap.add_argument("--model", default=DEFAULT_INIT,
                    help="reader for the free reading (labels)")
    ap.add_argument("--det", default=DEFAULT_DET)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--init", default=DEFAULT_INIT)
    ap.add_argument("--synth", default=DEFAULT_SYNTH)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-bars", type=int, default=300)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global SOURCE
    SOURCE = a.source
    if a.cmd == "plan":
        if not a.plan:
            ap.error("--plan is required")
        cmd_plan(a)
        return
    if a.cmd in ("labels", "all"):
        if not a.job:
            ap.error("--job is required")
        out = a.out
        if a.cmd == "all":
            a.out = os.path.join(out, "labels")
        if a.threads is None:
            a.threads = 4
        cmd_labels(a)
        a.out = out
        if a.cmd == "all":
            a.labels = os.path.join(out, "labels")
            a.out = os.path.join(out, "model")
            a.threads = 16
    if a.cmd in ("train", "all"):
        if a.threads is None:
            a.threads = 16
        if not a.labels:
            ap.error("--labels is required")
        cmd_train(a)


if __name__ == "__main__":
    main()
