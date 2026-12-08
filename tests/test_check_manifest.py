#!/usr/bin/env python3
"""Tests of check.py --manifest (generic mode) without the network:
the detector's class map is drawn by hand (staff, barlines, noteheads) and
handed in through a stand-in for predict().

Usage: python -I test_check_manifest.py      (plain asserts, prints "ok")
"""
import json
import os
import sys
import tempfile
from fractions import Fraction

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import check as E  # noqa: E402


def note(x, y, step, octave, voice="1", alter=0, **kw):
    return {"x": x, "y": y, "step": step, "alter": alter, "octave": octave,
            "dur": "1", "voice": voice, "chord": False, "rest": False,
            "tie": False} | kw


def drawn_page():
    """A 5-line staff (sp 20, bottom line y 180 = E4 under G2) between two
    barlines, with heads: x 150 a third G4+B4 (touching = ONE component),
    x 250 F4, x 350 C5, x 450 E5.  Returns (gray, class map)."""
    gray = np.full((300, 600), 255, np.uint8)
    pred = np.zeros((300, 600), np.uint8)
    for y in range(100, 181, 20):
        gray[y:y + 2, 40:560] = 0
        pred[y:y + 2, 40:560] = 1
    for x in (50, 550):
        gray[100:182, x:x + 2] = 0
        pred[100:182, x:x + 2] = 10
    for x, y in ((150, 160), (150, 140), (250, 170), (350, 130), (450, 110)):
        m = np.zeros_like(gray)
        cv2.ellipse(m, (x, y), (13, 11), 0, 0, 360, 255, -1)
        gray[m > 0] = 0
        pred[m > 0] = 2
    return gray, pred


class FakeModel:
    class out:
        out_channels = 17


def check_drawn(bars, tied=frozenset()):
    gray, pred = drawn_page()
    real = E.predict
    E.predict = lambda model, im, norm=False, conf=False: (
        pred, np.full(pred.shape, 255, np.uint8))
    try:
        for b in bars:
            for d in b["notes"]:
                d["dur"] = Fraction(d["dur"])
                d["fifths"] = b["key"]
        return E.manifest_page(gray, bars, FakeModel, set(tied))
    finally:
        E.predict = real


def test_clef_offsets():
    assert E.clef_offset_any("G2") == E.clef_offset("G2") == 30
    assert E.clef_offset_any("F4") == E.clef_offset("F4") == 18
    assert E.clef_offset_any("F3") == E.clef_offset("F3") == 20
    for c in ("C1", "C3", "C4"):
        assert E.clef_offset_any(c) == E.clef_offset(c)
    assert E.clef_offset_any("G2-8") == 23 and E.clef_offset_any("G2+15") == 44
    assert E.clef_offset_any("percussion") is None
    assert E.clef_offset_any(None) is None


def test_columns_and_pairing():
    assert E._columns([10, 100, 12, 50, 104], 5) == [[0, 2], [3], [1, 4]]
    # two notes, one head at the lower one: the upper note stays unpaired
    assert E.pair_column([150.0, 170.0], [171.0], 10.0, 1.6, 2.0) == {1: 0}
    # a head two steps off is not this note's head
    assert E.pair_column([150.0], [171.0], 10.0, 1.6, 2.0) == {}


def test_need_acc_two_voices():
    a = note(0, 0, "F", 4, "1", alter=1)
    b = note(0, 0, "F", 4, "2", alter=1)      # other voice, later in the bar
    c = note(0, 0, "B", 4, "1", alter=-1)     # in the key
    t = note(0, 0, "C", 5, "1", alter=1)      # may be tied in
    E.manifest_need_acc([[a], [b], [c], [t]], -2, {("C", 5, 1)})
    assert a["need_acc"] is True and c["need_acc"] is False
    assert b["need_acc"] is None and "another voice" in b["acc_skip"]
    assert t["need_acc"] is None and "tied" in t["acc_skip"]


def test_two_voices_on_a_staff():
    """The Ännchen bar 5 case and its neighbours: a merged third pairs note
    by note, a note without a head of its own is a phantom at ITS place, a
    head without a note is missed, a head a step off is a pitch_step."""
    bar = {"id": "b1", "clef": "G2", "key": 0, "notes": [
        note(150, 150, "B", 4, "1"), note(150, 150, "G", 4, "2"),
        note(250, 170, "A", 4, "1"), note(250, 170, "F", 4, "2"),
        note(450, 112, "D", 5, "1")]}
    res, st = check_drawn([bar])
    r = res["b1"]
    assert st["heads"] == 5 and st["head_components"] == 4, st
    assert st["notes"] == 5 and st["notes_paired"] == 4, st
    assert r["checked"] and r["flags"] == ["missed_note", "phantom_note",
                                           "pitch_step"], r
    assert r["flag_pos"] == [
        {"flag": "phantom_note", "x": 250, "y": 170},
        {"flag": "missed_note", "x": 350, "y": 130},
        {"flag": "pitch_step", "x": 450, "y": 110}], r["flag_pos"]
    assert "rhythm: two voices" in r["not_checked"]
    assert r["risk"] >= E.P_PARTIAL


def test_correct_bar_is_not_clean():
    """A right two-voice reading has no flags, but rhythm was not checked:
    its risk is the floor, never P_CLEAN."""
    bar = {"id": "b1", "clef": "G2", "key": 0, "notes": [
        note(150, 140, "B", 4, "1"), note(150, 160, "G", 4, "2"),
        note(250, 170, "F", 4, "2"), note(350, 130, "C", 5, "1"),
        note(450, 110, "E", 5, "1")]}
    r = check_drawn([bar])[0]["b1"]
    assert r["checked"] and r["flags"] == [] and r["review"] == [], r
    assert r["not_checked"] == ["rhythm: two voices", "tie: two voices"]
    assert r["risk"] == E.P_PARTIAL > E.P_CLEAN


def test_wrong_clef_and_unknown_clef():
    notes = [note(150, 140, "B", 4), note(150, 160, "G", 4, chord=True),
             note(250, 170, "F", 4), note(350, 130, "C", 5),
             note(450, 110, "E", 5)]
    r = check_drawn([{"id": "b", "clef": "C3", "key": 0,
                      "notes": [dict(n) for n in notes]}])[0]["b"]
    assert r["flags"] == ["pitch_clef"] and r["risk"] == E.P_FLAGGED, r
    assert "rhythm: chords" in r["not_checked"]
    r = check_drawn([{"id": "b", "clef": "TAB", "key": 0,
                      "notes": [dict(n) for n in notes]}])[0]["b"]
    assert "pitch: clef TAB not known" in r["not_checked"] and r["checked"]
    assert r["flags"] == [], r


def test_unchecked_bars():
    rest = {"x": None, "y": None, "dur": "4", "voice": "1", "chord": False,
            "rest": True, "tie": False}
    res, _st = check_drawn([
        {"id": "rest", "clef": "G2", "key": 0, "notes": [dict(rest)]},
        {"id": "off", "clef": "G2", "key": 0,
         "notes": [note(9000, 9000, "C", 5)]}])
    for r in res.values():
        assert r["checked"] is False and r["risk"] is None, r
        assert r["flags"] == [] and r["not_checked"], r
    assert "all: no note or rest position in the bar" in \
        res["rest"]["not_checked"]


def test_output_file():
    """Unreadable image: every bar unchecked; the file is deterministic
    (sorted keys, no paths or times) -- no detector needed."""
    with tempfile.TemporaryDirectory() as d:
        man = os.path.join(d, "m.json")
        json.dump({"version": 1, "pages": [{"image": "none.png", "bars": [
            {"id": "z", "clef": "G2", "key": 0, "notes": [
                note(1, 1, "C", 4)]},
            {"id": "a", "clef": "F4", "key": -2, "notes": []}]}]},
            open(man, "w"))
        outs = []
        for name in ("o1.json", "sub/o2.json"):
            E.run_manifest(man, os.path.join(d, name), None, "x.pt",
                           log=lambda *a, **k: None)
            outs.append(open(os.path.join(d, name)).read())
        assert outs[0] == outs[1] and d not in outs[0]
        doc = json.loads(outs[0])
        assert list(doc["bars"]) == ["a", "z"] and doc["model"] == "x.pt"
        for r in doc["bars"].values():
            assert r == {"checked": False, "flags": [], "flag_pos": [],
                         "risk": None, "review": [], "not_checked": [
                             "all: page image not readable"]}, r


def test_photo_second_split():
    """--photo: two heads a second apart, side by side and touching (one
    component 2.0 x 1.4 sp), are two heads; without --photo one (default
    output unchanged)."""
    sp = 10
    hm = np.zeros((60, 80), np.uint8)
    cv2.ellipse(hm, (30, 30), (5, 4), 0, 0, 360, 1, -1)     # lower head
    cv2.ellipse(hm, (39, 25), (5, 4), 0, 0, 360, 1, -1)     # upper, offset
    n, lab, st, cen = cv2.connectedComponentsWithStats(hm, 8)
    assert n == 2
    P = {"head_lab": lab, "head_ids": np.array([1]), "head_st": st[1:],
         "head_c": cen[1:]}
    w, h = st[1, 2] / sp, st[1, 3] / sp
    assert E.SECOND_W <= w < E.SPLIT_W and E.SECOND_H <= h < E.SPLIT_H, (w, h)
    assert len(E.split_heads(P, sp)[0]) == 1
    try:
        E.PHOTO_SPLIT = True
        hc, comp, parts = E.split_heads(P, sp)
    finally:
        E.PHOTO_SPLIT = False
    assert len(hc) == 2 and list(parts) == [2, 2], hc
    assert hc[0][0] < 35 < hc[1][0] and hc[0][1] > hc[1][1], hc


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
