#!/usr/bin/env python3
"""Tests of ink_ledger.py (E11d pixel ledger) without a detector: the class map
(labels v5) is drawn by hand and handed in through a stand-in for predict().

Usage: python -I test_ink_ledger.py      (plain asserts, prints "ok")
"""
import json
import os
import sys
from fractions import Fraction

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import ink_ledger as L  # noqa: E402
from inkmap_omr import detector  # noqa: E402
from inkmap_omr.detector_train import PIX_CLASSES_V5  # noqa: E402

C = {n: i for i, n in enumerate(PIX_CLASSES_V5)}


def note(x, y, step, octave, dur="1", **kw):
    return {"x": x, "y": y, "step": step, "alter": 0, "octave": octave, "dur": dur,
            "voice": "1", "chord": False, "rest": False, "tie": False} | kw


def page(dot=False, extra_head=False, rest=False, hollow_at=None):
    """A 5-line staff (sp 20, lines y 100-180) between barlines x 50 / 550; filled heads
    at x 150 G4, 250 F4, 350 C5, 450 E5 (G2 clef); optional: a dot right of the head at
    250, a fifth head at x 300, a rest at x 400, the head at hollow_at drawn hollow."""
    gray = np.full((300, 600), 255, np.uint8)
    pred = np.zeros((300, 600), np.uint8)
    for y in range(100, 181, 20):
        gray[y:y + 2, 40:560] = 0
        pred[y:y + 2, 40:560] = C["staff"]
    for x in (50, 550):
        gray[100:182, x:x + 2] = 0
        pred[100:182, x:x + 2] = C["barline"]
    heads = [(150, 160), (250, 170), (350, 130), (450, 110)] + ([(300, 150)] if extra_head else [])
    for x, y in heads:
        m = np.zeros_like(gray)
        cv2.ellipse(m, (x, y), (13, 11), 0, 0, 360, 255, -1)
        if hollow_at == x:
            cv2.ellipse(m, (x, y), (7, 5), 0, 0, 360, 0, -1)
            gray[m > 0] = 0
            pred[m > 0] = C["notehead_hollow"]
        else:
            gray[m > 0] = 0
            pred[m > 0] = C["notehead"]
    if dot:
        cv2.circle(gray, (275, 166), 4, 0, -1)
        pred[(gray == 0) & (np.hypot(*np.mgrid[0:300, 0:600][::-1] - np.array([275, 166])[:, None, None]) <= 4.5)] = C["dot"]
    if rest:
        gray[135:165, 396:404] = 0
        pred[135:165, 396:404] = C["rest"]
    return gray, pred


BARS = [{"id": "P1/s1/b1", "clef": "G2", "key": 0, "notes": [
    note(150, 160, "G", 4), note(250, 170, "F", 4), note(350, 130, "C", 5), note(450, 110, "E", 5)]}]


def run(bars=BARS, marks=None, noise_fn=None, **kw):
    gray, pred = page(**kw)
    real = detector.predict
    detector.predict = lambda model, im, norm=False, conf=False: (
        pred, np.full(pred.shape, 250, np.uint8))
    try:
        bars = [dict(b, notes=[dict(d) for d in b["notes"]]) for b in bars]
        return L.page_ledger(gray, bars, None, list(PIX_CLASSES_V5), marks, None, noise_fn)
    finally:
        detector.predict = real


def test_values():
    assert L.base_value("3/2") == (Fraction(1), 1)
    assert L.base_value("1/3") == (Fraction(1, 2), 0)       # triplet eighth
    assert L.base_value("7/2") == (Fraction(2), 2)
    assert L.base_value("8") == (Fraction(8), 0)
    assert L.undot(1.5) == 1.0 and L.undot(0.5) == 0.5 and L.undot(6) == 4.0


def test_clean_bar():
    res, st = run()
    r = res["P1/s1/b1"]
    assert r["checked"] and st["groups"] == 1, (r, st)
    assert not r["signs"], r["signs"]
    assert "fermata: the reading's marks not given" in r["not_checked"]
    res, _ = run(marks={})
    assert not res["P1/s1/b1"]["not_checked"], res


def test_dot_head_rest_unclaimed():
    res, _ = run(dot=True, extra_head=True, rest=True, marks={})
    s = res["P1/s1/b1"]["signs"]
    assert set(s) >= {"ink.dot_unclaimed", "ink.head_unclaimed", "ink.rest_unclaimed"}, s
    assert s["ink.head_unclaimed"]["pos"] == [[300, 150]], s
    assert 0.9 < s["ink.dot_unclaimed"]["conf"] <= 1.0
    # the dotted reading claims the dot
    bars = [dict(BARS[0], notes=[dict(d, dur="3/2") if d["x"] == 250 else d for d in BARS[0]["notes"]])]
    res, _ = run(bars=bars, dot=True, marks={})
    assert "ink.dot_unclaimed" not in res["P1/s1/b1"]["signs"], res
    # a dotted reading without a dot on the page
    res, _ = run(bars=bars, marks={})
    assert "ink.dot_missing" in res["P1/s1/b1"]["signs"], res


def test_hollow_read_filled():
    res, _ = run(hollow_at=350, marks={})
    s = res["P1/s1/b1"]["signs"]
    assert s.get("ink.hollow_mismatch", {}).get("pos") == [[350, 130]], s


def test_deterministic():
    a = json.dumps(run(dot=True, extra_head=True, rest=True), sort_keys=True)
    b = json.dumps(run(dot=True, extra_head=True, rest=True), sort_keys=True)
    assert a == b


def test_noise_model_explains_ink():
    """a blob the net calls paper is unexplained ink; with a noise map over it, known
    noise (noise_sp2), and the component signs stay as they were"""
    gray, pred = page()
    blob = np.zeros(gray.shape, bool)
    blob[60:90, 300:340] = True          # 30 x 40 px = 3 sp² above the staff, class paper

    def run_blob(noise_fn=None):
        g2 = gray.copy()
        g2[blob] = 0
        real = detector.predict
        detector.predict = lambda model, im, norm=False, conf=False: (
            pred, np.full(pred.shape, 250, np.uint8))
        try:
            bars = [dict(b, notes=[dict(d) for d in b["notes"]]) for b in BARS]
            return L.page_ledger(g2, bars, None, list(PIX_CLASSES_V5), {}, None, noise_fn)
        finally:
            detector.predict = real
    a, _ = run_blob()
    b, st = run_blob(lambda flat: np.where(blob, 250, 0).astype(np.uint8))
    a, b = a["P1/s1/b1"], b["P1/s1/b1"]
    assert a["unexplained_sp2"] >= 2.5 and "ink.unexplained" in a["signs"], a
    assert b["unexplained_sp2"] == 0.0 and "ink.unexplained" not in b["signs"], b
    assert b["noise_sp2"] >= 2.5 and a["noise_sp2"] == 0.0
    assert st["dots"] == 0 and st["dots_mostly_noise"] == 0
    # below the threshold nothing changes
    c, _ = run_blob(lambda flat: np.where(blob, 200, 0).astype(np.uint8))
    assert c["P1/s1/b1"] == a


def test_no_position():
    bars = [{"id": "x", "clef": "G2", "key": 0, "notes": [note(None, None, "C", 5)]}]
    res, _ = run(bars=bars)
    assert res["x"]["checked"] is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
