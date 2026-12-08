#!/usr/bin/env python3
"""E11c reader: real bars as training data (the "train on gold bars"
experiment).  Works on the v1 reader (partitur cf0f62f, strips --det lm) and on
reader v2 (strips --det v5; the metre of the movement is given as the
forced ctx token, as reader_eval.py real --ctx given does).

  strips   detector class maps + staff strips of real voice pages (as
           reader_eval.py strips, for any page directory; shards)
  read     free v1 reading of every strip -> bars per staff, aligned with
           the corpus bars (merge.align) -> which bars stand on which staff
  labels   token labels of the real staves by TRUTH-CONSTRAINED decoding:
           the reader decodes every staff, but in the bars that have a
           target reading only tokens that keep the bar equal to that
           reading are allowed.  What a reading cannot tell (which rests
           are printed, redundant accidentals, ties, fermatas, the
           spelling) is thereby decided by the reader from the page, so
           the labels stay "what is printed".  One label file per gold
           definition:
             truth  every bar, target = the edition's checked reading
             cons   cross-edition consensus: target = homr's reading of
                    the scan where it is the vote winner, the winner is
                    held by >= 2 editions and >= 2 engines, the checker
                    raised no flag and the bar is complete; loss only there
             agree  one-scan gold: target = homr's reading of that scan
                    where the scan's other reader (Audiveris; NBA only)
                    agrees and the checker raised no flag; loss only there
             homr1  one-scan, one engine: homr's reading where the checker
                    raised no flag (the only "gold" a BGA-like scan with a
                    single reader has)
             hall   no gold rule at all: homr's reading of every bar (the
                    stress test: does the reader learn homr's errors?)
           (gold set "scan" of reader_finetune.py = agree where the scan has
           a second reader, else homr1)
  gold     counts per definition: bars, wrong labels against data/

Usage:
  reader_real.py strips --pages DIR --out DIR [--shard K/N] [--model L,M]
                      [--det v5 | --det-model unet_det_N_v9gen2.pt]
  reader_real.py read   --real DIR --model reader.pt [--shard K/N]
  reader_real.py labels --real DIR --model reader.pt [--shard K/N]
  reader_real.py gold   --real DIR
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402

HELDOUT = {1, 5, 12, 23}


def cmd_strips(a):
    import cv2
    import torch
    from . import reader_data as D
    from . import staffspace
    from .detector import DEFAULT_MODEL, load_model
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    if a.det_model:             # any fine detector, e.g. v9gen2 (reader v4)
        model = load_model(a.det_model, fine=True)
    elif a.det == "v5":
        model = load_model(D.V5_MODEL, fine=True)
    else:
        model = load_model(a.model or DEFAULT_MODEL)
    K = model.out.out_channels
    k, n = (int(x) for x in a.shard.split("/"))
    man = json.load(open(os.path.join(a.pages, "manifest.json")))
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "cls"), exist_ok=True)
    mf = os.path.join(a.out, f"pages-{a.host}{k}of{n}.jsonl")
    done = set()
    for f in glob.glob(os.path.join(a.out, "pages-*.jsonl")):
        done |= {json.loads(l)["id"] for l in open(f)}
    if a.skip and os.path.exists(a.skip):
        done |= set(open(a.skip).read().split())
    meta = open(mf, "a")
    todo = [p for p in man if p["id"] not in done]
    if a.rev:
        todo.reverse()
    for p in todo[k::n]:
        if os.path.exists(os.path.join(a.out, "strips", p["id"] + ".npz")):
            continue
        gray = cv2.imread(os.path.join(a.pages, p["id"] + ".png"),
                          cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        t0 = time.time()
        cf = os.path.join(a.out, "cls", p["id"] + ".npz")
        if os.path.exists(cf):
            cls = np.load(cf)["cls"]
        else:
            cls = D.predict_dev(model, gray)
            np.savez_compressed(cf, cls=cls)
        staff = cls == 1
        sp = D.refine_sp(staff, staffspace.estimate(gray)[0] or 20.0)
        sts = [(s_,) + D.strip(cls, gray, s_, sp, K=K)
               for s_ in D.find_staves(staff, sp)]
        arrs = {}
        for j, (_s, m, g) in enumerate(sts):
            arrs[f"m{j}"], arrs[f"g{j}"] = m, g
        np.savez_compressed(os.path.join(a.out, "strips", p["id"] + ".npz"),
                            **arrs)
        meta.write(json.dumps(dict(p, sp=round(sp, 2), staves=[
            [int(s[0][0]), int(s[0][1]), round(s[0][4])] for s in sts],
            strip_ok=[bool(D.strip_check(s[1])[0]) for s in sts],
            sec=round(time.time() - t0, 1)), sort_keys=True) + "\n")
        meta.flush()
        print(p["id"], len(sts), "staves", flush=True)



# ---------------------------------------------------------------- reading

def load_pages(real):
    pages = []
    for f in sorted(glob.glob(os.path.join(real, "pages*.jsonl"))):
        pages += [json.loads(l) for l in open(f)]
    seen, out = set(), []
    for p in sorted(pages, key=lambda p: p["id"]):
        if p["id"] not in seen:        # a page done on two machines
            seen.add(p["id"])
            out.append(p)
    return out


def cmd_read(a):
    """Free (unconstrained) v1 reading of every strip -> read/<id>.json."""
    import torch
    from . import reader_data as D
    from . import reader_eval as E
    from .reader_model import load, strip_input
    torch.set_num_threads(a.threads)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    movements = json.load(open(os.path.join(D.GEMEINFREI,
                                            "movements.json")))
    k, n = (int(x) for x in a.shard.split("/"))
    out = os.path.join(a.real, a.tag)
    os.makedirs(out, exist_ok=True)
    for i, p in enumerate(load_pages(a.real)):
        of = os.path.join(out, p["id"] + ".json")
        if i % n != k or os.path.exists(of):
            continue
        z = np.load(strip_file(a.real, p["id"]))
        rows = []
        prefix = ctx_prefix(model, movements, p["mvt"])
        for j in range(len(p["staves"])):
            x = strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
            if x.shape[2] > D.MAX_W:
                x = x[:, :, :D.MAX_W]
            r = E.read_strip(model, x, "cpu", prefix=prefix)
            rows.append({"ids": r["ids"],
                         "p": [round(v, 4) for v in r["p"]]})
        with open(of + ".tmp", "w") as f:
            json.dump(rows, f)
        os.replace(of + ".tmp", of)
        print(p["id"], len(rows), flush=True)


def ctx_prefix(model, movements, mvt):
    """Reader v2 (vocabulary beyond v1's 88): the metre of the movement as
    the forced first token (reader_tokens ctx:A/B); v1: no prefix."""
    if model.cfg["n_vocab"] <= T.N_VOCAB_V1:
        return None
    t_ = (movements.get(str(mvt)) or {}).get("time", "?")
    return [T.TOK.get(f"ctx:{t_}", T.TOK["ctx:?"])]


# ------------------------------------------------------------ gold bars

def load_flags(work, mvt):
    """{reading: {bar number: (recommended flag?, any review reason?)}}
    from the production checker (MDIR/check/*.flags.json) through the
    bar -> measure maps of the merge report."""
    mdir = work if mvt == 1 else os.path.join(work, "mvt", str(mvt))
    out = {}
    for v in "SATB":
        mf = os.path.join(mdir, "merged", v + ".json")
        if not os.path.exists(mf):
            continue
        maps = json.load(open(mf)).get("maps") or {}
        for name, mp in maps.items():
            ff = os.path.join(mdir, "check", name + ".flags.json")
            if not os.path.exists(ff):
                continue
            fl = json.load(open(ff))
            rec = set(fl.get("recommended", []))
            d = {}
            for b, mi in enumerate(mp):
                if mi is None:
                    continue
                kinds = fl.get("bars", {}).get(str(mi), [])
                d[b + 1] = (bool(rec.intersection(kinds)),
                            bool(fl.get("review", {}).get(str(mi))))
            out[name] = d
    return out


def bar_gold(b, src, voice, flags, tr):
    """Gold levels of one corpus bar for the scan `src` -> dict:
       homr   the scan's homr reading (homrf where the clef was forced)
       cons / agree / homr1   bool (see the module text)."""
    import merge
    name = f"{src}-homr-{voice}"
    hname = name
    if f"{src}-homrf-{voice}" in b["readings"]:
        hname = f"{src}-homrf-{voice}"
    hr = b["readings"].get(hname)
    fl = flags.get(name, {}).get(b["bar"])
    e11_ok = fl is not None and not fl[0] and not fl[1]
    out = {"homr": hr, "cons": False, "agree": False, "homr1": False,
           "hall": hr is not None}
    if hr is None or hr == "R":
        return out
    win = b.get("winner")
    agree = [n for n, r in b["readings"].items() if r == win]
    eds = {n.split("-")[0] for n in agree}
    engs = {n.split("-")[1].replace("homrf", "homr") for n in agree}
    try:
        import editions
        ev = editions.fmt_to_events(hr)
        complete = bool(ev) and merge.length_ok(merge.key(
            [(o, p, d, t, None, False) for o, p, d, t in ev]))
    except Exception:
        complete = False
    out["cons"] = bool(hr == win and len(eds) >= 2 and len(engs) >= 2
                       and e11_ok and complete)
    aud = b["readings"].get(f"{src}-aud-{voice}")
    out["agree"] = bool(aud is not None and aud == hr and e11_ok)
    out["homr1"] = bool(e11_ok)
    return out


def reoct(fmt_s, ref_s):
    """A reading moved by whole octaves to where the reference reading of
    the bar lies (the corpus readings of some voices sit an octave off:
    their octave comes from norm.py's range rule, not from the page)."""
    import merge
    a, b = fmt_key(fmt_s) if fmt_s else None, \
        fmt_key(ref_s) if ref_s else None
    if not a or not b or a == ("R",) or b == ("R",):
        return fmt_s
    pa = [p for _o, p, _d in a if p is not None]
    pb = [p for _o, p, _d in b if p is not None]
    if not pa or not pb:
        return fmt_s
    k = 12 * round((sum(pb) / len(pb) - sum(pa) / len(pa)) / 12)
    if not k:
        return fmt_s
    return merge.fmt(tuple((o, None if p is None else p + k, d)
                           for o, p, d in a))


def signature(fmt_s):
    """Transposition-free form of a bar (intervals + lengths), None for
    bars with fewer than 4 notes: to find held-out tunes in training
    movements."""
    if not fmt_s or fmt_s == "R":
        return None
    ev = [t.split("/", 1) for t in fmt_s.split()]
    names = "C C# D D# E F F# G G# A A# B".split()
    ps = []
    for nm, _d in ev:
        if nm == "r":
            ps.append(None)
        else:
            i = 2 if nm[1] == "#" else 1
            ps.append(names.index(nm[:i]) + 12 * int(nm[i:]))
    notes = [p for p in ps if p is not None]
    if len(notes) < 4:
        return None
    base = notes[0]
    return tuple((None if p is None else p - base, d)
                 for p, (_n, d) in zip(ps, ev))


def corpus_rows(work, mvt, voice):
    cf = os.path.join(work, "corpus", f"mvt-{mvt}", f"{voice}.jsonl")
    if not os.path.exists(cf):
        return None
    return [json.loads(l) for l in open(cf)]


def heldout_signatures(work):
    sig = set()
    for mvt in sorted(HELDOUT):
        for v in "SATB":
            for b in corpus_rows(work, mvt, v) or []:
                s = signature(b.get("checked"))
                if s:
                    sig.add(s)
    return sig


# ------------------------------------------- truth-constrained decoding

FREE = None


class Auto:
    """Token automaton of one staff: header, then one bar per entry of
    `bars` (a merge key = tuple of (onset, midi, quarters), ("R",), or None
    for a bar without a target, which the reader writes freely).  allowed()
    gives the token ids that may come next, push() takes the chosen one."""

    def __init__(self, clef, key, shift, bar_q, bars, prev_last=None,
                 next_first=None):
        self.bottom = T.CLEF_BOTTOM[clef]
        self.kalt = T.key_alter(key)
        self.clef, self.key, self.shift = clef, key, shift
        self.bar_q = Fraction(bar_q)
        self.bars = list(bars)
        self.phase = "clef"
        self.bi = -1
        self.tied = None
        self.wild = prev_last          # midi a tie may bring in, or None
        self.next_first = next_first
        self.spans = []
        self.n = 0                     # tokens pushed
        self.free_tok = [T.TOK[t] for t in (
            list(T.ACCS) + [f"p{p}" for p in range(T.POS_MIN, T.POS_MAX + 1)]
            + ["r"] + [f"d{v}" for v in T.VALUES] + [".", "..", "t3", "~",
                                                    "^"])]

    # -- bar set-up
    def _open(self):
        self.bi += 1
        self.start_tok = self.n
        self.state = {}
        self.sub = "start"
        self.ei = 0
        self.count = 0
        self.ev = None
        if self.bi >= len(self.bars):
            self.phase = "eos"
            return
        tgt = self.bars[self.bi]
        if tgt is None:
            return
        if tgt == ("R",):
            self.ev = [("R", self.bar_q)]
            return
        ev = []
        on = Fraction(0)
        for o, p, d in tgt:
            if Fraction(o) != on:
                ev = None
                break
            on += Fraction(d)
            if p is None:
                ev.append(("r", Fraction(d)))
            else:
                sd = split_dur(Fraction(d))
                if sd is None:
                    ev = None
                    break
                ev.append(("n", p - self.shift, sd))
        if ev is None:                 # cannot be written: free bar
            self.bars[self.bi] = None
        self.ev = ev

    def _midi_next(self):
        """MIDI of the note after event ei-1 (None: a rest follows,
        -1: unknown, anything goes)."""
        if self.ei < len(self.ev):
            e = self.ev[self.ei]
            return e[1] if e[0] == "n" else None
        nb = self.bi + 1
        if nb < len(self.bars):
            t = self.bars[nb]
            if t is None:
                return -1
            if t == ("R",) or t[0][1] is None:
                return None
            return t[0][1] - self.shift
        return self.next_first if self.next_first is not None else -1

    def _implied(self, pos):
        d = self.bottom + pos
        if self.tied and self.tied[0] == pos:
            return self.tied[1]
        return self.state.get(d, self.kalt[T.LETTERS[d % 7]])

    def _start_set(self, ei=None, core=False):
        """Tokens that may start event ei.  A note: its staff position
        when no accidental is needed, or a single accidental (the double
        ones are left out: a bar that needs one is written freely).
        core=True: without the accidentals when a plain position will do
        (a redundant accidental is only taken when the reader sees it)."""
        ei = self.ei if ei is None else ei
        if ei >= len(self.ev):
            return [T.TOK["|"]]
        e = self.ev[ei]
        if e[0] in ("r", "R"):
            return [T.TOK["r"]]
        m = e[1]
        out = []
        accs = set()
        for pos in range(T.POS_MIN, T.POS_MAX + 1):
            d = self.bottom + pos
            if T.midi_of(d, self._implied(pos)) == m:
                out.append(T.TOK[f"p{pos}"])
            elif self.wild is not None and self.wild == m and \
                    any(T.midi_of(d, x) == m for x in (-1, 0, 1)):
                out.append(T.TOK[f"p{pos}"])   # tie from the staff before
            for tok, x in T.ACCS.items():
                if abs(x) <= 1 and T.midi_of(d, x) == m:
                    accs.add(T.TOK[tok])
        if core and out:
            return out
        if core and accs:
            # an accidental is needed and the reader offers none: the
            # in-key spelling (sharps in sharp keys, flats in flat keys)
            _d, alt = spell(m, self.key)
            if T.TOK[T.ACC_TOK[alt]] in accs:
                return [T.TOK[T.ACC_TOK[alt]]]
        return out + sorted(accs)

    def allowed(self, core=False):
        """Token ids that may come next.  core=True: the subset to choose
        from when the reader's own first choice is not allowed -- without
        the optional signs (tie, fermata, redundant accidental, time
        signature), which are only written when the reader sees them."""
        if self.phase == "clef":
            return [T.TOK[f"clef:{self.clef}"]]
        if self.phase == "key":
            return [T.TOK[f"key:{self.key}"]]
        if self.phase in ("eos", "done"):
            return [T.EOS]
        if self.phase == "time" and not core:
            return [T.TOK[f"time:{t}"] for t in T.TIMES] + self._bar_allowed()
        return self._bar_allowed(core)

    def _bar_allowed(self, core=False):
        if self.bars[self.bi] is None:         # free bar
            if self.count >= 70:
                return [T.TOK["|"]]
            return self.free_tok + ([T.TOK["|"]] if self.count >= 2 else [])
        s = self.sub
        if s == "start":
            return self._start_set(core=core)
        if s == "acc":
            m = self.ev[self.ei][1]
            return [T.TOK[f"p{pos}"] for pos in range(T.POS_MIN,
                                                      T.POS_MAX + 1)
                    if T.midi_of(self.bottom + pos, self.acc) == m]
        if s == "val":
            return [T.TOK[f"d{self.ev[self.ei][2][0]}"]]
        if s == "dot":
            return [T.TOK["." if self.ev[self.ei][2][1] == 1 else ".."]]
        if s == "tup":
            return [T.TOK["t3"]]
        if s == "post":
            out = self._start_set(core=core)
            if core:
                return out
            if self.tie_ok:
                out = out + [T.TOK["~"]]
            if self.ferm_ok:
                out = out + [T.TOK["^"]]
            return out
        if s == "rstart":
            return [T.TOK["r"]]
        if s == "rv":
            rem = self.rem
            if rem.denominator % 3 == 0:
                out = [T.TOK[f"d{v}"] for v in T.VALUES
                       if T.quarters(v, 0, 3) <= rem]
            else:
                out = [T.TOK[f"d{v}"] for v in T.VALUES
                       if T.quarters(v) <= rem]
            if self.whole_ok and T.TOK["d1"] not in out:
                out.append(T.TOK["d1"])
            return out
        if s == "rtup":
            return [T.TOK["t3"]]
        if s == "rdot":
            out = []
            q = T.quarters(self.rv)
            for tok, dots in ((".", 1), ("..", 2)):
                if T.quarters(self.rv, dots) <= self.rem:
                    out.append(T.TOK[tok])
            if q <= self.rem:
                out += [T.TOK["r"]] if self.rem - q > 0 else \
                    self._start_set(self.ei + 1)
            if self.whole_ok and self.rv == 1 and T.TOK["|"] not in out:
                out.append(T.TOK["|"])         # full-bar rest
            return out
        raise RuntimeError(s)

    def _note_done(self):
        e = self.ev[self.ei]
        d = self.bottom + self.pos
        if self.acc is not None:
            alter = self.acc
            self.state[d] = alter
        else:
            alter = self._implied(self.pos)
            if T.midi_of(d, alter) != e[1]:    # tie from the staff before
                alter = e[1] - T.midi_of(d, 0)
        self.last = (self.pos, alter)
        self.tied = None
        self.wild = None
        self.ei += 1
        nxt = self._midi_next()
        self.tie_ok = nxt == -1 or nxt == e[1]
        self.ferm_ok = True
        self.sub = "post"

    def _rest_piece(self, q):
        """A rest of q quarters is complete."""
        self.rem -= q
        self.whole_ok = False
        if self.rem > 0:
            self.sub = "rstart"
        else:
            self.ei += 1
            self.sub = "start"

    def push(self, tok):
        t = T.VOCAB[tok]
        self.n += 1
        if self.phase == "clef":
            self.phase = "key"
            return
        if self.phase == "key":
            self._open()
            if self.phase != "eos":
                self.phase = "time"
            return
        if self.phase == "eos":
            self.phase = "done"
            return
        if self.phase == "time":
            self.phase = "bar"
            if t.startswith("time:"):
                self.start_tok = self.n
                return
        self.count += 1
        self._feed(t)

    def _feed(self, t):
        if t == "|":
            self.spans.append((self.start_tok, self.n - 1))
            self.wild = None
            self._open()
            return
        if self.bars[self.bi] is None:
            self.tied = None
            return
        s = self.sub
        if s == "post":
            if t == "~":
                self.tied = self.last
                self.tie_ok = False
                return
            if t == "^":
                self.ferm_ok = self.tie_ok = False
                return
            s = self.sub = "start"
        if s == "start":
            self.acc = None
            if t in T.ACCS:
                self.acc = T.ACCS[t]
                self.sub = "acc"
            elif t == "r":
                e = self.ev[self.ei]
                self.rem = e[1]
                self.whole_ok = e[0] == "R"
                self.sub = "rv"
                self.tied = None
                self.wild = None
            else:
                self.pos = int(t[1:])
                self.sub = "val"
        elif s == "acc":
            self.pos = int(t[1:])
            self.sub = "val"
        elif s == "val":
            _v, dots, tup = self.ev[self.ei][2]
            if dots:
                self.sub = "dot"
            elif tup:
                self.sub = "tup"
            else:
                self._note_done()
        elif s == "dot":
            if self.ev[self.ei][2][2]:
                self.sub = "tup"
            else:
                self._note_done()
        elif s == "tup":
            self._note_done()
        elif s == "rstart":
            self.sub = "rv"
        elif s == "rv":
            self.rv = int(t[1:])
            if self.rem.denominator % 3 == 0 and not (
                    self.whole_ok and self.rv == 1):
                self.sub = "rtup"
            else:
                self.sub = "rdot"
        elif s == "rtup":
            self._rest_piece(T.quarters(self.rv, 0, 3))
        elif s == "rdot":
            if t == ".":
                self._rest_piece(T.quarters(self.rv, 1))
            elif t == "..":
                self._rest_piece(T.quarters(self.rv, 2))
            else:
                self._rest_piece(T.quarters(self.rv))
                self._feed(t)
        else:
            raise RuntimeError(s)


def spell(midi, key):
    """MIDI -> (diatonic number, alteration), in-key spelling first
    (reader_data.spell)."""
    kalt = T.key_alter(key)
    pc = midi % 12
    for i, l in enumerate(T.LETTERS):
        if (T.SEMI[i] + kalt[l]) % 12 == pc:
            a = kalt[l]
            break
    else:
        if pc in T.SEMI:
            i, a = T.SEMI.index(pc), 0
        elif key >= 0:
            i, a = T.SEMI.index(pc - 1), 1
        else:
            i, a = T.SEMI.index(pc + 1), -1
    o = (midi - a - T.SEMI[i]) // 12 - 1
    return o * 7 + i, a


def split_dur(q):
    for v in T.VALUES:
        for dots in (0, 1, 2):
            if T.quarters(v, dots) == q:
                return v, dots, 0
        if T.quarters(v, 0, 3) == q:
            return v, 0, 3
    return None


def constrained(model, mem, mmask, auto, max_len=None, prefix=None):
    """Greedy decoding inside the automaton.  Returns (ids, p of each id
    under the unconstrained softmax, was the id the free argmax?) or None
    when the automaton has no way on.  prefix: forced first tokens (the
    metre context of reader v2); they are in ids but not pushed into the
    automaton, so automaton spans are shifted by len(prefix)."""
    forced = list(prefix or [])
    import math
    import torch
    max_len = max_len or model.cfg["max_len"] - 1
    cross = [l.cross.kv(mem) for l in model.dec]
    caches = [None] * len(model.dec)
    ids, ps, top = [], [], []
    tok = T.BOS
    for t in range(max_len):
        y = model.emb(torch.tensor([[tok]])) * math.sqrt(model.d) + \
            model.pos.weight[t][None, None]
        for i, l in enumerate(model.dec):
            y, caches[i] = l.step(y, caches[i], cross[i][0], cross[i][1],
                                  mmask)
        p = torch.softmax(model.out(model.dec_norm(y))[0, 0].float(), -1)
        if forced:
            tok = forced.pop(0)
            ids.append(tok)
            ps.append(float(p[tok]))
            top.append(True)
            continue
        al = auto.allowed()
        if not al:
            return None
        best = int(torch.argmax(p))
        if best in al:
            tok = best
        else:
            al = auto.allowed(core=True) or al
            tok = al[int(torch.argmax(p[torch.tensor(al)]))]
        ids.append(tok)
        ps.append(float(p[tok]))
        top.append(best == tok)
        auto.push(tok)
        if tok == T.EOS:
            return ids, ps, top
    return None


def strip_file(real, pid):
    f = os.path.join(real, "strips", pid + ".npz")
    return f if os.path.exists(f) else os.path.join(real, pid + ".npz")


def fmt_key(f):
    import merge
    import editions
    if f == "R":
        return ("R",)
    ev = editions.fmt_to_events(f)
    if not ev:
        return None
    return merge.key([(o, p, d, t, None, False) for o, p, d, t in ev])


def cmd_labels(a):
    """labels-K.jsonl: one row per usable real staff with its token labels
    (see the module text)."""
    import torch
    import merge
    from . import reader_data as D
    from . import reader_eval as E
    import voices as V
    from edition_truth import load_truth, truth_for
    from .reader_model import load, strip_input
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    movements = json.load(open(os.path.join(D.GEMEINFREI,
                                            "movements.json")))
    et = load_truth()

    work = a.work or D.WORK
    sig_h = heldout_signatures(work)
    k, n = (int(x) for x in a.shard.split("/"))
    by = defaultdict(list)
    for p in load_pages(a.real):
        by[(p["mvt"], p["src"], p["voice"])].append(p)
    out = open(os.path.join(a.real, f"labels-{k}of{n}.jsonl"), "w")
    stat = Counter()
    if a.pages:                 # only voices whose pages are all there
        need = Counter((p["mvt"], p["src"], p["voice"]) for p in json.load(
            open(os.path.join(a.pages, "manifest.json"))))
        for g in sorted(by):
            if len({p["id"] for p in by[g]}) != need[g]:
                stat["voices_incomplete"] += 1
                del by[g]
    flag_cache = {}
    for gi, ((mvt, src, voice), plist) in enumerate(sorted(by.items())):
        if gi % n != k:
            continue
        rows = corpus_rows(work, mvt, voice)
        name = f"{src}-homr-{voice}"
        if not rows or not (a.truth_only or any(name in b["readings"]
                                                for b in rows)):
            continue
        if mvt not in flag_cache:
            flag_cache[mvt] = load_flags(work, mvt)
        flags = flag_cache[mvt]
        cfg = movements.get(str(mvt)) or {}
        num, den = (int(x) for x in cfg.get("time", "4/4").split("/"))
        bar_q = Fraction(4 * num, den)
        prefix = ctx_prefix(model, movements, mvt)
        off = len(prefix or [])
        staves, where = [], []
        for p in sorted(plist, key=lambda p: p["page"]):
            rd = json.load(open(os.path.join(a.real, a.tag,
                                             p["id"] + ".json")))
            for j, r in enumerate(rd):
                staves.append(E.staff_bars(r))
                where.append((p, j))
        table = V.NBA_CLEF if src == "nba" else V.BGA_CLEF \
            if src in ("bga", "bga2") else None
        clef_given = E.CLEF_NAME.get(table[voice]) if table else None
        truths, template = [], []
        for b in rows:
            tr = truth_for(et, b, name) if b.get("checked") is not None \
                else None
            truths.append(tr)
            template.append(fmt_key(tr if tr is not None else (
                b.get("checked") or b.get("winner") or "R")) or ("R",))
        keys, _confs, _raw, info = E.build_reading(
            staves, voice, "given", clef_given, cfg.get("key"), bar_q)
        idx, _cost = merge.align(keys, template)
        clef = clef_given or info[0]
        key = cfg.get("key") if isinstance(cfg.get("key"), int) else info[1]
        shift = info[2]
        # measure index -> staff
        staff_of = []
        for si, s in enumerate(staves):
            staff_of += [si] * len(s[2])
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
            if lo != prev_hi + 1:          # bars between staves: whose?
                okst[si] = False
                if x:
                    okst[order[x - 1]] = False
        if order and rng_[order[-1]][1] != len(rows) - 1:
            okst[order[-1]] = False
        stat["staves"] += len(staves)
        stat["staves_no_bar"] += len(staves) - len(order)
        gold = [bar_gold(b, src, voice, flags, tr)
                for b, tr in zip(rows, truths)]
        for bi, g in enumerate(gold):      # octave: as the reader sees it
            if g["homr"] and idx[bi] is not None:
                g["homr"] = reoct(g["homr"], merge.fmt(keys[idx[bi]]))
        for si in order:
            p, j = where[si]
            if not okst[si]:
                stat["staves_edge_unclear"] += 1
                continue
            if not p["strip_ok"][j]:
                stat["staves_strip_off"] += 1
                continue
            lo, hi = rng_[si]
            z = np.load(strip_file(a.real, p["id"]))
            x = strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
            if x.shape[2] > D.MAX_W:
                stat["staves_too_wide"] += 1
                continue
            mem, mmask = model.encode(x[None], torch.tensor([x.shape[2]]))

            def last_note(bi):
                kk = template[bi] if 0 <= bi < len(rows) else None
                if not kk or kk == ("R",) or kk[-1][1] is None:
                    return None
                return kk[-1][1] - shift

            def first_note(bi):
                kk = template[bi] if 0 <= bi < len(rows) else None
                if not kk or kk == ("R",) or kk[0][1] is None:
                    return None
                return kk[0][1] - shift

            def decode(targets):
                tg = list(targets)
                for _try in range(4):
                    au = Auto(clef, key, shift, bar_q, tg,
                              prev_last=last_note(lo - 1),
                              next_first=first_note(hi + 1))
                    res = constrained(model, mem, mmask, au, prefix=prefix)
                    if res is not None:
                        return res, au
                    if au.bi >= len(tg) or tg[au.bi] is None:
                        return None, au
                    tg[au.bi] = None            # this bar: write freely
                return None, au

            t_truth = [fmt_key(truths[bi]) if truths[bi] is not None
                       else None for bi in range(lo, hi + 1)]
            sets = {}
            res, au = decode(t_truth)
            if res is None:
                stat["staves_no_path"] += 1
                continue

            def pack(res, au, targets):
                ids, ps, top = res
                sp_ = [(s_ + off, e_ + off) for s_, e_ in au.spans]
                return {"ids": ids, "spans": [list(x_) for x_ in sp_],
                        "forced": [au.bars[i] is not None
                                   for i in range(len(targets))],
                        "minp": [round(min(ps[s_:e_ + 1]), 5)
                                 for s_, e_ in sp_],
                        "free": [all(top[s_:e_ + 1])
                                 for s_, e_ in sp_]}
            sets["truth"] = pack(res, au, t_truth)
            for nm in ("cons", "agree", "homr1", "hall"):
                tg = []
                for bi in range(lo, hi + 1):
                    g = gold[bi]
                    tg.append(fmt_key(g["homr"]) if g[nm]
                              else t_truth[bi - lo])
                if tg != t_truth:
                    res2, au2 = decode(tg)
                    if res2 is None:
                        stat[f"staves_no_path_{nm}"] += 1
                        continue
                    sets[nm] = pack(res2, au2, tg)
            fr = {bi: (merge.fmt(keys[idx[bi]]) if idx[bi] is not None
                       else None) for bi in range(lo, hi + 1)}
            bars = []
            for bi in range(lo, hi + 1):
                g = gold[bi]
                bars.append({"bar": rows[bi]["bar"], "truth": truths[bi],
                             "homr": g["homr"], "cons": g["cons"],
                             "agree": g["agree"], "homr1": g["homr1"],
                             "hall": g["hall"],
                             "recur": signature(truths[bi]) in sig_h,
                             "v1": fr[bi]})
            out.write(json.dumps({
                "id": p["id"], "j": j, "mvt": mvt, "src": src,
                "voice": voice, "width": int(x.shape[2]), "clef": clef,
                "key": key, "shift": shift, "bars": bars, "sets": sets},
                sort_keys=True) + "\n")
            out.flush()
            stat["staves_labelled"] += 1
            stat["bars"] += len(bars)
        print(mvt, src, voice, dict(stat), flush=True)
    json.dump(dict(stat), open(os.path.join(
        a.real, f"labels-{k}of{n}.stat.json"), "w"), sort_keys=True)


def load_labels(real):
    rows = []
    for f in sorted(glob.glob(os.path.join(real, "labels-*of*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    return sorted(rows, key=lambda r: (r["mvt"], r["src"], r["voice"],
                                       r["id"], r["j"]))


def eff_set(row, gset):
    """"scan" = the gold one scan can give: two readers agreeing where the
    scan has two (NBA: homr and Audiveris), else homr with no flag."""
    if gset == "scan":
        return "agree" if row["src"] == "nba" else "homr1"
    return gset


def label_set(row, gset):
    g = eff_set(row, gset)
    return row["sets"].get(g) or row["sets"]["truth"]


def bar_weight(row, bi, gset, recur_out=True):
    """Is bar bi of a labelled staff trained on under gold set `gset`?
    -> (use, label is right)."""
    b = row["bars"][bi]
    gset = eff_set(row, gset)
    s = label_set(row, gset)
    if not s["forced"][bi] or b["truth"] is None and gset == "truth":
        return False, None
    if recur_out and b["recur"]:
        return False, None
    if gset == "truth":
        return True, True
    if not b[gset]:
        return False, None
    return True, b["homr"] == b["truth"]


def cmd_gold(a):
    rows = load_labels(a.real)
    st = defaultdict(Counter)
    for r in rows:
        for bi, b in enumerate(r["bars"]):
            if b["truth"] is None:
                st[(r["src"], "no_truth")]["bars"] += 1
                continue
            v1_ok = b["v1"] == b["truth"]
            homr_ok = b["homr"] == b["truth"]
            c = st[(r["src"], "all")]
            c["bars"] += 1
            c["v1_right"] += v1_ok
            c["homr_right"] += homr_ok
            c["recur"] += b["recur"]
            c["rest_bar"] += b["truth"] == "R"
            for g in ("truth", "cons", "agree", "homr1", "scan", "hall"):
                use, right = bar_weight(r, bi, g)
                if not use:
                    continue
                c = st[(r["src"], g)]
                c["bars"] += 1
                c["label_wrong"] += not right
                c["v1_right"] += v1_ok
                c["homr_right"] += homr_ok
                c["rest_bar"] += b["truth"] == "R"
                s = label_set(r, g)
                c["label_is_v1_free_choice"] += s["free"][bi]
                c["label_minp_lt_0.01"] += s["minp"][bi] < 0.01
    rep = {f"{k[0]}/{k[1]}": dict(v) for k, v in sorted(st.items())}
    rep["staves"] = len(rows)
    for f in sorted(glob.glob(os.path.join(a.real, "labels-*.stat.json"))):
        for k, v in json.load(open(f)).items():
            rep.setdefault("stat", {})
            rep["stat"][k] = rep["stat"].get(k, 0) + v
    print(json.dumps(rep, indent=1, sort_keys=True))
    json.dump(rep, open(os.path.join(a.real, "gold.json"), "w"), indent=1,
              sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--pages")
    ap.add_argument("--out")
    ap.add_argument("--real")
    ap.add_argument("--model")
    ap.add_argument("--det", default="lm", choices=["lm", "v5"],
                    help="strips: detector v5 (32 classes, reader v2) or L+M (v1)")
    ap.add_argument("--det-model", default=None,
                    help="strips: a detector model file with its own classes "
                         "(e.g. unet_det_N_v9gen2.pt); wins over --det")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rev", action="store_true",
                    help="strips: pages in reverse order")
    ap.add_argument("--skip", default=None,
                    help="strips: file with page ids done elsewhere")
    ap.add_argument("--host", default="",
                    help="strips: tag for the page list file")
    ap.add_argument("--truth-only", action="store_true",
                    help="labels: also scans the corpus has no homr reading of "
                         "(bga2): truth labels only")
    ap.add_argument("--tag", default="read", help="directory of the free "
                    "reading under --real")
    ap.add_argument("--work", default=None,
                    help="work directory with corpus/ and mvt/ (default: "
                         "the project's)")
    a = ap.parse_args()
    {"strips": cmd_strips, "read": cmd_read, "labels": cmd_labels,
     "gold": cmd_gold}[a.cmd](a)


if __name__ == "__main__":
    main()
