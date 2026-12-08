#!/usr/bin/env python3
"""E11c reader: token vocabulary and conversions.

The reader writes what is PRINTED on one staff, not what sounds:

  <bos> [ctx:A/B] clef:C key:N [time:A/B] { event* | }* <eos>

  event   = [v1|v2] head {+ head}* dD [.|..] [t3] [~] [^]   a note or chord
          | [v1|v2] r dD [.|..] [t3]                        a rest
  head    = [acc] pP
  pP      staff position in diatonic steps above the bottom staff line
          (p0 = bottom line, p8 = top line, p-2 = first ledger line below)
  acc     the printed accidental (acc:# acc:b acc:n acc:## acc:bb), absent
          when none is printed
  +       the next head sits on the same stem (a chord); heads from the
          bottom up
  v1 v2   two voices on one staff: the event belongs to the upper voice
          (stems up) or the lower one (stems down).  Events are written in
          the order of their onsets, v1 before v2 at the same onset.  An
          event without a mark belongs to both voices (a shared rest, a
          chord on one stem, a bar printed as one voice).
  dD      printed note value 1 2 4 8 16 32 64 and 0 = breve, "." dotted,
          t3 triplet member
  ~       tie to the next note, ^ fermata, | barline (every bar ends with one)
  ctx:A/B the metre the staff stands in when the caller knows it (from the
          project or from an earlier staff), ctx:? when not.  It is not
          read from the strip: it is always given to the decoder as a
          forced first token, so the reader can use the bar length the way
          a musician does.  time:A/B is the PRINTED time signature.

Why positions and printed accidentals: that is what the detector's class
maps show.  Letter names need the clef, sounding pitch needs the key and the
accidental-carry rule of the edition; both are applied afterwards by
`to_measures`, where the clef and key can come from the reader's own tokens
or from the project (as norm.py does for homr), and where the carry rule is
ordinary code that can differ per edition.

`to_measures` gives norm.py's measure lists
[onset, midi, dur, tie, name, fermata] (durations in quarters), so
merge.key / merge.fmt apply unchanged.  `to_voices` gives the same for
staves with chords or two voices, with the voice of every note.

The vocabulary only grows at its end: ids of older models stay valid
(a model stores the size of the vocabulary it was trained with).
"""
from fractions import Fraction

CLEFS = ["treble", "bass", "soprano", "alto", "tenor", "treble_8"]
# diatonic number (octave * 7 + index in CDEFGAB, C4 = 28) of the bottom line
CLEF_BOTTOM = {"treble": 30, "bass": 18, "soprano": 28, "alto": 24,
               "tenor": 22, "treble_8": 23}
TIMES = ["4/4", "3/4", "2/4", "2/2", "3/2", "3/8", "6/8", "9/8", "12/8",
         "6/4", "4/2"]
POS_MIN, POS_MAX = -12, 20
VALUES = [1, 2, 4, 8, 16, 32, 64]
ACCS = {"acc:#": 1, "acc:b": -1, "acc:n": 0, "acc:##": 2, "acc:bb": -2}
ACC_TOK = {v: k for k, v in ACCS.items()}

VOCAB = (["<pad>", "<bos>", "<eos>"]
         + [f"clef:{c}" for c in CLEFS]
         + [f"key:{k}" for k in range(-7, 8)]
         + [f"time:{t}" for t in TIMES]
         + ["|"] + list(ACCS)
         + [f"p{p}" for p in range(POS_MIN, POS_MAX + 1)]
         + ["r"] + [f"d{v}" for v in VALUES]
         + [".", "..", "t3", "~", "^", "+"])
N_VOCAB_V1 = len(VOCAB)                    # 88: the prototype of 29 Nov
VOCAB += ["v1", "v2", "ctx:?"] + [f"ctx:{t}" for t in TIMES] + ["d0"]
BREVE = 0                                  # the value of a breve in events
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, EOS = 0, 1, 2
VOICE_TOK = {1: "v1", 2: "v2"}

LETTERS = "CDEFGAB"
SEMI = [0, 2, 4, 5, 7, 9, 11]
SHARP_ORDER = "FCGDAEB"


def key_alter(sig):
    """Letter -> alteration of a key signature with `sig` sharps (<0 flats)."""
    alt = {l: 0 for l in LETTERS}
    for l in (SHARP_ORDER[:sig] if sig > 0 else SHARP_ORDER[::-1][:-sig]):
        alt[l] = 1 if sig > 0 else -1
    return alt


def midi_of(d, alter):
    """Diatonic number + alteration -> MIDI (C4 = 28 -> 60)."""
    return 12 * (d // 7 + 1) + SEMI[d % 7] + alter


def name_of(d, alter):
    acc = {0: "", 1: "#", -1: "b", 2: "##", -2: "bb"}[alter]
    return f"{LETTERS[d % 7]}{acc}{d // 7}"


def quarters(value, dots=0, tup=0):
    q = Fraction(4, value) if value else Fraction(8)       # 0: breve
    q = q * {0: Fraction(1), 1: Fraction(3, 2), 2: Fraction(7, 4)}[dots]
    return q * Fraction(2, 3) if tup else q


def event_tokens(e):
    """One event dict (see reader_data) -> its tokens."""
    if e["kind"] == "bar":
        return ["|"]
    out = []
    if e.get("voice"):
        out.append(VOICE_TOK[e["voice"]])
    if e["kind"] == "rest":
        out.append("r")
    else:
        heads = e.get("heads") or [(e["pos"], e.get("acc"))]
        for k, (pos, acc) in enumerate(heads):
            if k:
                out.append("+")
            if acc is not None:
                out.append(ACC_TOK[acc])
            out.append("p%d" % max(POS_MIN, min(POS_MAX, pos)))
    out.append("d%d" % e["value"])
    if e.get("dots"):
        out.append("." if e["dots"] == 1 else "..")
    if e.get("tup"):
        out.append("t3")
    if e["kind"] == "note":
        if e.get("tie"):
            out.append("~")
        if e.get("ferm"):
            out.append("^")
    return out


def staff_tokens(clef, key, time, events, ctx=None):
    """ctx: the metre of the staff ("3/8"), "?" when unknown, None for the
    prototype's format without the token."""
    out = ["<bos>"]
    if ctx is not None:
        out.append(f"ctx:{ctx}" if f"ctx:{ctx}" in TOK else "ctx:?")
    out += [f"clef:{clef}", f"key:{key}"]
    if time:
        out.append(f"time:{time}")
    for e in events:
        out += event_tokens(e)
    return out + ["<eos>"]


def parse(tokens):
    """Token strings -> (clef, key, time, bars); a bar is a list of event
    dicts {kind, pos, acc, heads, voice, value, dots, tup, tie, ferm, i}
    where i is the index of the event's first token, heads the list of
    (pos, acc) of a note from the bottom up (pos/acc = the first head) and
    voice 0 (no mark), 1 or 2.  Tolerant: malformed pieces are skipped (the
    reader's output is not guaranteed to be grammatical)."""
    clef = key = time = None
    bars, cur, ev = [], [], None

    def close():
        nonlocal ev
        if ev is not None and ev.get("value") is not None:
            cur.append(ev)
        ev = None

    pend_acc = None
    pend_voice = None          # (voice, token index)
    chord = False              # a "+" was read: the next head joins ev
    for i, t in enumerate(tokens):
        if t in ("<bos>", "<pad>") or t.startswith("ctx:"):
            continue
        if t == "<eos>":
            break
        if t.startswith("clef:"):
            clef = clef or t[5:]
        elif t.startswith("key:"):
            key = int(t[4:]) if key is None else key
        elif t.startswith("time:"):
            time = time or t[5:]
        elif t == "|":
            close()
            bars.append(cur)
            cur = []
            pend_acc = pend_voice = None
            chord = False
        elif t in ("v1", "v2"):
            close()
            pend_voice = (int(t[1]), i)
            pend_acc = None
            chord = False
        elif t == "+":
            chord = ev is not None and ev["kind"] == "note" and \
                ev["value"] is None
        elif t in ACCS:
            if not chord:
                close()
            pend_acc = (ACCS[t], i)
        elif t == "r" or (t[0] == "p" and t[1:].lstrip("-").isdigit()):
            if chord and t != "r":
                ev["heads"].append((int(t[1:]),
                                    pend_acc[0] if pend_acc else None))
                pend_acc = None
                chord = False
                continue
            close()
            chord = False
            ev = {"kind": "rest" if t == "r" else "note", "value": None,
                  "dots": 0, "tup": 0, "tie": False, "ferm": False, "i": i,
                  "acc": None, "voice": 0}
            if t != "r":
                ev["pos"] = int(t[1:])
                if pend_acc:
                    ev["acc"], ev["i"] = pend_acc
                ev["heads"] = [(ev["pos"], ev["acc"])]
            if pend_voice:
                ev["voice"], ev["i"] = pend_voice
            pend_acc = pend_voice = None
        elif ev is not None:
            if t[0] == "d" and t[1:].isdigit():
                ev["value"] = int(t[1:])
            elif t == ".":
                ev["dots"] = 1
            elif t == "..":
                ev["dots"] = 2
            elif t == "t3":
                ev["tup"] = 3
            elif t == "~":
                ev["tie"] = True
            elif t == "^":
                ev["ferm"] = True
    close()
    if cur:
        bars.append(cur)
    return clef, key, time, bars


def is_full_rest(bar):
    return len(bar) == 1 and bar[0]["kind"] == "rest" and \
        bar[0]["value"] == 1 and not bar[0]["dots"]


def to_voices(bars, clef, key, bar_q=None, tied_in=None):
    """Parsed bars -> per bar a list of [onset, midi, dur, tie, name,
    fermata, voice] (fractions as strings, rests with midi None), in the
    order of the tokens; chords give one entry per head with the same
    onset.  Onsets run per voice; an event without a voice mark starts
    where the later of the two voices stands and moves both.

    Accidental rule (the modern one, as rendered for training): a printed
    accidental holds for its staff position to the end of the bar, for both
    voices; the continuation of a tie keeps the pitch of the tied note.  A
    bar that is one undotted whole rest is a full-bar rest of length bar_q.
    tied_in: {(voice, pos): alter} of the ties open at the start (from the
    previous staff); returns (bars, tied_out)."""
    bottom = CLEF_BOTTOM[clef]
    kalt = key_alter(key)
    out = []
    tied = dict(tied_in or {})
    for bar in bars:
        state = {}
        on = {1: Fraction(0), 2: Fraction(0)}
        mm = []
        whole_rest = is_full_rest(bar)
        for e in bar:
            du = quarters(e["value"], e["dots"], e["tup"])
            if whole_rest and bar_q:
                du = Fraction(bar_q)
            v = e.get("voice", 0)
            vs = (v,) if v else (1, 2)
            o = max(on[x] for x in vs)
            if e["kind"] == "rest":
                mm.append([str(o), None, str(du), False, None, False, v])
                for x in vs:
                    tied = {k: a for k, a in tied.items() if k[0] != x}
            else:
                now = {}
                for pos, acc in e.get("heads") or [(e["pos"], e["acc"])]:
                    d = bottom + pos
                    cont = [tied[(x, pos)] for x in vs if (x, pos) in tied]
                    if acc is not None:
                        alter = acc
                        state[d] = alter
                    elif cont:
                        alter = cont[0]
                    else:
                        alter = state.get(d, kalt[LETTERS[d % 7]])
                    mm.append([str(o), midi_of(d, alter), str(du), e["tie"],
                               name_of(d, alter), e["ferm"], v])
                    if e["tie"]:
                        for x in vs:
                            now[(x, pos)] = alter
                tied = {k: a for k, a in tied.items() if k[0] not in vs}
                tied.update(now)
            for x in vs:
                on[x] = o + du
        out.append(mm)
    return out, tied


def to_measures(bars, clef, key, bar_q=None, tied_in=None):
    """Parsed bars of a ONE-voice staff -> norm.py measures [[onset, midi,
    dur, tie, name, fermata], ...] (strings for the fractions, as norm.py
    writes them); see to_voices for the rules.  Voice marks are ignored for
    the onsets (the events follow each other), a chord gives its heads at
    one onset.  tied_in / tied_out: (pos, alter) of an open tie, or None."""
    one = [[dict(e, voice=0) for e in bar] for bar in bars]
    t_in = None
    if tied_in:
        t_in = {(1, tied_in[0]): tied_in[1], (2, tied_in[0]): tied_in[1]}
    vv, tied = to_voices(one, clef, key, bar_q, t_in)
    t_out = None
    for (_v, pos), alter in sorted(tied.items()):
        t_out = (pos, alter)
    return [[m[:6] for m in mm] for mm in vv], t_out


def bar_fills(bar):
    """Printed length of a parsed bar in quarters per voice: (upper, lower);
    (None, None) for a full-bar rest, whose length is the bar's."""
    if is_full_rest(bar):
        return None, None
    on = {1: Fraction(0), 2: Fraction(0)}
    for e in bar:
        du = quarters(e["value"], e["dots"], e["tup"])
        v = e.get("voice", 0)
        vs = (v,) if v else (1, 2)
        o = max(on[x] for x in vs)
        for x in vs:
            on[x] = o + du
    return on[1], on[2]


def bar_fill(bar):
    """Printed length of a parsed bar in quarters (None for a full-bar
    rest).  Two voices that do not fill the bar alike give -1: no valid
    length."""
    a, b = bar_fills(bar)
    if a is None:
        return None
    if any(e.get("voice") for e in bar) and a != b:
        return Fraction(-1)
    return a


if __name__ == "__main__":
    print(len(VOCAB), "tokens")
    evs = [{"kind": "note", "pos": 2, "acc": 1, "value": 8, "tie": True},
           {"kind": "note", "pos": 2, "acc": None, "value": 4, "dots": 1},
           {"kind": "bar"},
           {"kind": "rest", "value": 1}, {"kind": "bar"}]
    toks = staff_tokens("treble", 2, "3/8", evs)
    print(" ".join(toks))
    c, k, t, bars = parse(toks)
    print(c, k, t, to_measures(bars, c, k, bar_q=Fraction(3, 2)))
    evs = [{"kind": "note", "heads": [(2, None), (4, 1)], "pos": 2,
            "value": 4},
           {"kind": "note", "pos": 6, "acc": None, "value": 8, "voice": 1},
           {"kind": "note", "pos": 4, "acc": None, "value": 4, "voice": 2,
            "tie": True},
           {"kind": "note", "pos": 5, "acc": -1, "value": 8, "voice": 1},
           {"kind": "rest", "value": 4}, {"kind": "bar"},
           {"kind": "note", "pos": 4, "acc": None, "value": 2, "voice": 2},
           {"kind": "note", "pos": 6, "acc": None, "value": 2, "voice": 1},
           {"kind": "bar"}]
    toks = staff_tokens("treble", 2, None, evs, ctx="3/4")
    print(" ".join(toks))
    c, k, t, bars = parse(toks)
    print([bar_fill(b) for b in bars])
    for mm in to_voices(bars, c, k)[0]:
        print(mm)
