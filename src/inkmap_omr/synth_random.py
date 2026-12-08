#!/usr/bin/env python3
"""E11b: procedural ("random music") synthetic pages — not tied to BWV 248.

The faithful/augmented/system kinds of synth_corpus.py only show what the
checked BWV 248 corpus contains: a few keys/metres, major-key spelling,
vocal ranges, G2/F4 clefs, one monophonic voice per staff.  This generator
draws everything at random so the detector (and later Track B) learns glyph
shape and layout independent of one work's musical statistics:

  keys       all 15 signatures, major and minor
  metres     2/4 3/4 4/4 2/2 3/2 3/8 6/8 9/8 12/8
  clefs      treble, bass, soprano, alto, tenor, treble_8 (C clefs are what
             the old vocal prints use and engine error #1 in E10)
  pitch      diatonic random walk with leaps; chromatic alterations beyond
             the key (sharps/flats/naturals, rare doubles)
  rhythm     whole..32nd, dotted, triplets, rests, ties, grace notes
  markings   slurs, staccato/accent/tenuto, fermata, trill, mordent,
             dynamics, lyrics (pseudo-syllables), beamed or vocal-style
             flagged (\\autoBeamOff)
  texture    mono (one voice), duet (two voices on one staff, stems
             up/down, shared/shifted heads), piano (grand staff, chords,
             RH optionally two voices)
  layout     short ragged line (1-2 bars) or justified system 3-7 bars,
             100-160 staff spaces long (NBA ~150)

Pixel labels come from synth_color.py (it re-renders the kept .ly with
Score-level colors, which reach every voice and staff).  The JSON label row
keeps the generated events per voice for later token-level use.

Pages land in <out>/<variant>/<9NN>-R/ — numeric pseudo-movement ids >= 900
in groups of 50 pages, so detector_train.split_by_movement can hold out
whole groups.  --shard K/N renders every N-th page (parallel runs).

Usage: synth_random.py --pages 1200 [--start 0] [--shard 0/1]
                       [--variants clean,scan,photo] [--out ../../../work/synth]
"""
import argparse
import json
import os
import random
import sys
import tempfile
import zlib
from fractions import Fraction

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEMEINFREI = os.path.normpath(os.path.join(HERE, ".."))
WORK = os.path.normpath(os.path.join(GEMEINFREI, "..", "..", "..", "work"))
sys.path.insert(0, os.path.normpath(os.path.join(
    GEMEINFREI, "..", "..", "..", "sheetscan", "bench")))
import degrade  # noqa: E402
from synth_corpus import render, STAFF_SIZE  # noqa: E402

LETTERS = "cdefgab"
SHARP_ORDER = "fcgdaeb"
# key signature (number of sharps, <0 flats) -> major / minor tonic names
MAJOR = {-7: "ces", -6: "ges", -5: "des", -4: "aes", -3: "ees", -2: "bes",
         -1: "f", 0: "c", 1: "g", 2: "d", 3: "a", 4: "e", 5: "b", 6: "fis",
         7: "cis"}
MINOR = {-7: "aes", -6: "ees", -5: "bes", -4: "f", -3: "c", -2: "g",
         -1: "d", 0: "a", 1: "e", 2: "b", 3: "fis", 4: "cis", 5: "gis",
         6: "dis", 7: "ais"}
TIMES = [("4/4", 4), ("3/4", 3), ("2/4", 2), ("2/2", 4), ("3/2", 6),
         ("3/8", 1.5), ("6/8", 3), ("9/8", 4.5), ("12/8", 6)]
TIME_W = [4, 3, 2, 2, 1, 1, 2, 1, 1]
# clef -> centre diatonic step (index into c,d,..b over octaves; step 0 =
# LilyPond c,,, ) chosen so the centre is the middle staff line
STEP = lambda letter, octave: octave * 7 + LETTERS.index(letter)
CLEFS = {"treble": STEP("b", 4), "bass": STEP("d", 3),
         "alto": STEP("c", 4), "tenor": STEP("a", 3),
         "soprano": STEP("g", 4), "treble_8": STEP("b", 3)}
CLEF_W = {"treble": 4, "bass": 3, "alto": 2, "tenor": 2, "soprano": 2,
          "treble_8": 1}
SYLL = ("ka la me ri do sa ne to lu mi re fa so la ti ber ge wal den "
        "un der ho he lie be glo ri a in ex cel sis de o et pax").split()
# base durations in quarters -> LilyPond
DUR = {4: "1", 2: "2", 1: "4", Fraction(1, 2): "8", Fraction(1, 4): "16",
       Fraction(1, 8): "32"}


def key_alter(sig):
    """Diatonic letter -> alteration (+1/-1/0) for a key signature."""
    alt = {l: 0 for l in LETTERS}
    if sig > 0:
        for l in SHARP_ORDER[:sig]:
            alt[l] = 1
    elif sig < 0:
        for l in SHARP_ORDER[::-1][:-sig]:
            alt[l] = -1
    return alt


def note_name(step, alter):
    """Diatonic step + alteration -> absolute LilyPond pitch (c' = C4)."""
    letter = LETTERS[step % 7]
    octave = step // 7                 # 3 -> c (C3), 4 -> c' (C4)
    acc = {2: "isis", 1: "is", 0: "", -1: "es", -2: "eses"}[alter]
    name = letter + acc                # LilyPond accepts ees/aes forms
    marks = "'" * (octave - 3) if octave >= 3 else "," * (3 - octave)
    return name + marks


class Gen:
    def __init__(self, rng):
        self.rng = rng

    def durations(self, bar_q, density, compound):
        """Random duration sequence filling bar_q quarters; items are
        (lily_duration, quarters) or ('tuplet', [3 x lily], quarters)."""
        r = self.rng
        left = Fraction(bar_q).limit_denominator(8)
        out = []
        pool = [4, 2, 1, Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
        # density 0..1 shifts weight toward short values
        w = [0.3, 1.2, 3, 3 + 3 * density, 1 + 4 * density, 0.3 + 1.5 * density]
        if compound:
            w[2] *= 0.5
            w[3] *= 1.5
        while left > 0:
            if not compound and left >= Fraction(1, 2) and r.random() < 0.06:
                # triplet of 8ths spans a quarter, of 16ths an 8th
                base = r.choice([Fraction(1, 2), Fraction(1, 4)])
                tot = base * 2
                if tot <= left:
                    out.append(("tuplet", DUR[base], tot))
                    left -= tot
                    continue
            cand = [(d, wt) for d, wt in zip(pool, w) if d <= left]
            d = r.choices([c[0] for c in cand], [c[1] for c in cand])[0]
            dotted = d * Fraction(3, 2) <= left and d >= Fraction(1, 4) \
                and r.random() < 0.18
            q = d * Fraction(3, 2) if dotted else d
            out.append((DUR[d] + ("." if dotted else ""), None, q))
            left -= q
        return out

    def pitch(self, state, lo, hi, sig_alt, chroma):
        r = self.rng
        step = state["step"]
        jump = r.choices([0, 1, 2, 3, 4, 5, 7], [1, 6, 3, 1.5, 1, 0.5, 0.4])[0]
        step += jump * r.choice([-1, 1])
        if step < lo or step > hi:
            step = state["step"] - (step - state["step"])
        step = max(lo, min(hi, step))
        state["step"] = step
        alt = sig_alt[LETTERS[step % 7]]
        if r.random() < chroma:
            alt = r.choices([alt + 1, alt - 1, 0], [2, 2, 1])[0]
            alt = max(-2, min(2, alt))
        return step, alt

    def voice(self, bars, bar_q, compound, centre, spread, sig_alt, opts,
              chord_p=0.0):
        """One voice as LilyPond tokens + event labels."""
        r = self.rng
        lo, hi = centre - spread, centre + spread
        state = {"step": centre + r.randint(-2, 2)}
        toks, events = [], []
        slur_open = 0
        density = r.random()
        last_tok_note = None
        for b in range(bars):
            for d, aux, q in self.durations(bar_q, density, compound):
                if d == "tuplet":
                    notes = []
                    for _ in range(3):
                        s, a = self.pitch(state, lo, hi, sig_alt, opts["chroma"])
                        notes.append(note_name(s, a) + aux)
                        events.append({"bar": b, "pitches": [[s, a]],
                                       "dur": str(q / 3), "tuplet": 3})
                    toks.append("\\tuplet 3/2 { " + " ".join(notes) + " }")
                    last_tok_note = None
                    continue
                if r.random() < opts["rest"] and "force" not in state:
                    toks.append("r" + d)
                    events.append({"bar": b, "pitches": [], "dur": str(q)})
                    last_tok_note = None
                    continue
                forced = state.pop("force", None)
                s, a = self.pitch(state, lo, hi, sig_alt, opts["chroma"])
                pitches = [(s, a)]
                if forced:                     # tie target: same pitches
                    pitches = forced
                    s, a = forced[0]
                    state["step"] = s
                elif chord_p and r.random() < chord_p:
                    for iv in r.sample([2, 4, 5, 7], r.randint(1, 3)):
                        s2 = s + iv if s + iv <= hi + 4 else s - iv
                        pitches.append((s2, sig_alt[LETTERS[s2 % 7]]))
                pitches = sorted(set(pitches))
                head = (note_name(*pitches[0]) if len(pitches) == 1 else
                        "<" + " ".join(note_name(*p) for p in pitches) + ">")
                grace = ""
                if r.random() < opts["grace"]:
                    gs, ga = s + r.choice([-1, 1]), 0
                    grace = "\\acciaccatura " + note_name(
                        gs, sig_alt[LETTERS[gs % 7]]) + "8 "
                art = ""
                if r.random() < opts["artic"]:
                    art += r.choice(["-.", "->", "--", "\\staccato",
                                     "\\tenuto", "\\accent"])
                if r.random() < opts["orn"]:
                    art += r.choice(["\\trill", "\\mordent", "\\turn",
                                     "\\prall"])
                if r.random() < opts["fermata"]:
                    art += "\\fermata"
                if r.random() < opts["dyn"]:
                    art += r.choice(["\\pp", "\\p", "\\mp", "\\mf", "\\f",
                                     "\\ff", "\\sf", "\\fp"])
                tok = grace + head + d + art
                if slur_open == 0 and r.random() < opts["slur"]:
                    tok += "("
                    slur_open = r.randint(1, 3)
                elif slur_open:
                    slur_open -= 1
                    if slur_open == 0:
                        tok += ")"
                tie = False
                if r.random() < opts["tie"] and slur_open == 0:
                    tok += "~"
                    tie = True
                toks.append(tok)
                events.append({"bar": b, "pitches": [list(p) for p in pitches],
                               "dur": str(q), "tie": tie})
                last_tok_note = len(toks) - 1
                if tie:
                    state["force"] = pitches   # next note repeats them
            # a tie followed by a rest/tuplet just loses its arc; pixel
            # labels follow the render, so they stay exact either way
        if slur_open:
            toks[-1] += ")"
        return toks, events


def build_page(rng, idx):
    g = Gen(rng)
    texture = rng.choices(["mono", "duet", "piano"], [5, 2.5, 2.5])[0]
    time, bar_q = rng.choices(TIMES, TIME_W)[0]
    compound = time.endswith("/8") and time != "3/8"
    sig = rng.randint(-7, 7) if rng.random() < 0.7 else rng.randint(-3, 3)
    minor = rng.random() < 0.4
    tonic = (MINOR if minor else MAJOR)[sig]
    sig_alt = key_alter(sig)
    system = rng.random() < 0.6
    bars = rng.choices([3, 4, 5, 6, 7], [1, 2, 3, 3, 1])[0] if system \
        else rng.choice([1, 2])
    opts = {"chroma": rng.choice([0.02, 0.08, 0.2]),
            "rest": rng.choice([0.05, 0.12, 0.25]),
            "grace": 0.02, "artic": rng.choice([0, 0.1, 0.3]),
            "orn": rng.choice([0, 0.03]), "fermata": 0.03,
            "dyn": rng.choice([0, 0.05]), "slur": rng.choice([0, 0.15]),
            "tie": 0.05}
    beams_off = rng.random() < 0.35
    head = ["\\key %s \\%s" % (tonic, "minor" if minor else "major"),
            "\\time %s" % time]
    if beams_off:
        head.append("\\autoBeamOff")
    label = {"texture": texture, "time": time, "key": sig, "minor": minor,
             "bars": bars, "system": system, "beamed": not beams_off}
    lyrics = None

    if texture == "mono":
        clef = rng.choices(list(CLEF_W), list(CLEF_W.values()))[0]
        toks, ev = g.voice(bars, bar_q, compound, CLEFS[clef], 6, sig_alt,
                           opts)
        lyr = rng.random() < 0.35
        voice = ('\\new Voice = "v" { \\clef "%s" %s %s }'
                 % (clef, " ".join(head), " ".join(toks)))
        staff = "\\new Staff << %s >>" % voice
        if lyr:
            n = sum(1 for e in ev if e["pitches"])
            lyrics = [rng.choice(SYLL) for _ in range(n)]
            staff += ' \\new Lyrics \\lyricsto "v" { %s }' % " ".join(lyrics)
        music = staff
        label.update(clef=clef, voices={"v": ev}, lyrics=lyrics or [])
    elif texture == "duet":
        clef = rng.choices(["treble", "bass", "alto", "tenor", "soprano"],
                           [4, 3, 1, 1, 1])[0]
        c = CLEFS[clef]
        t1, e1 = g.voice(bars, bar_q, compound, c + 2, 4, sig_alt, opts)
        t2, e2 = g.voice(bars, bar_q, compound, c - 3, 4, sig_alt, opts)
        music = ('\\new Staff << \\clef "%s" %s '
                 '\\new Voice { \\voiceOne %s } '
                 '\\new Voice { \\voiceTwo %s } >>'
                 % (clef, " ".join(head), " ".join(t1), " ".join(t2)))
        label.update(clef=clef, voices={"up": e1, "down": e2})
    else:
        cp = rng.choice([0.15, 0.35, 0.6])
        rh_two = rng.random() < 0.4
        r1, e1 = g.voice(bars, bar_q, compound, CLEFS["treble"] + 1, 5,
                         sig_alt, opts, chord_p=0 if rh_two else cp)
        rh = "\\new Voice { %s %s }" % ("\\voiceOne" if rh_two else "",
                                        " ".join(r1))
        voices = {"rh": e1}
        if rh_two:
            r2, e2 = g.voice(bars, bar_q, compound, CLEFS["treble"] - 3, 4,
                             sig_alt, opts)
            rh += " \\new Voice { \\voiceTwo %s }" % " ".join(r2)
            voices["rh2"] = e2
        l1, el = g.voice(bars, bar_q, compound, CLEFS["bass"] - 1, 5,
                         sig_alt, opts, chord_p=cp * 0.7)
        voices["lh"] = el
        music = ('\\new PianoStaff << '
                 '\\new Staff << \\clef treble %s %s >> '
                 '\\new Staff << \\clef bass %s \\new Voice { %s } >> >>'
                 % (" ".join(head), rh, " ".join(head), " ".join(l1)))
        label.update(clef="piano", voices=voices)

    if system:
        spaces = rng.uniform(100, 160)
        width = spaces * STAFF_SIZE / 4 / 72 * 2.54
        paper = ("  paper-width = %.2f\\cm paper-height = 8\\cm "
                 "ragged-right = ##f\n  system-count = 1\n" % (width + 2))
        label["line_spaces"] = round(spaces, 1)
    else:
        paper = ("  paper-width = 15\\cm paper-height = 8\\cm "
                 "ragged-right = ##t\n")
    ly = ('\\version "2.24"\n#(set-global-staff-size %d)\n'
          '\\header { tagline = ##f }\n'
          '\\paper { indent = 0\\cm left-margin = 1\\cm right-margin = 1\\cm\n'
          '%s  print-page-number = ##f }\n'
          '\\score {\n  << %s >>\n'
          '  \\layout { \\context { \\Score \\remove "Bar_number_engraver" } }\n'
          '}\n' % (STAFF_SIZE, paper, music))
    return ly, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=1200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--variants", default="clean,scan,photo")
    ap.add_argument("--out", default=os.path.join(WORK, "synth"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    k, n = (int(x) for x in a.shard.split("/"))
    variants = a.variants.split(",")
    labfiles = {v: open(os.path.join(a.out, f"labels-{v}.jsonl"), "a")
                for v in variants}
    ok = bad = 0
    with tempfile.TemporaryDirectory() as td:
        for idx in range(a.start, a.start + a.pages):
            if idx % n != k:
                continue
            rng = random.Random(zlib.crc32(f"{a.seed}/{idx}".encode()))
            ly, label = build_page(rng, idx)
            img, lyp = render(ly, td, idx, a.dpi)
            if img is None:
                bad += 1
                continue
            group = f"{900 + idx // 50}-R"
            base = f"rnd{idx:05d}-{label['texture']}"
            for var in variants:
                out = os.path.join(a.out, var, group)
                os.makedirs(out, exist_ok=True)
                drng = np.random.default_rng(
                    zlib.crc32(f"{var}/{base}".encode()))
                imgv = img
                if var == "photo":
                    imgv = degrade.photo(img, drng)
                elif var == "scan":
                    imgv = degrade.scan(img, drng)
                png = os.path.join(out, base + ".png")
                cv2.imwrite(png, imgv)
                labfiles[var].write(json.dumps(
                    {**label, "id": f"{base}-{var}", "kind": "random",
                     "mvt": 900 + idx // 50, "png": png}) + "\n")
                labfiles[var].flush()
                if var == "clean":
                    import shutil
                    shutil.copyfile(lyp, os.path.join(out, base + ".ly"))
            ok += 1
    for f in labfiles.values():
        f.close()
    print(f"random pages: {ok} rendered, {bad} failed (shard {a.shard})")


if __name__ == "__main__":
    main()
