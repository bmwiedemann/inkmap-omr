#!/usr/bin/env python3
"""Smoke tests of the package: the command table, the paths rules, the bar helpers and
the shipped detector on a staff drawn by hand.

Usage: python -I test_smoke.py      (plain asserts, prints "ok")
"""
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import baralign, cli, paths  # noqa: E402


def test_commands():
    """Every command names a module of the package with a main guard."""
    for cmd, (mod, _help) in cli.COMMANDS.items():
        spec = importlib.util.find_spec("inkmap_omr." + mod)
        assert spec is not None, cmd
        assert 'if __name__ == "__main__":' in open(spec.origin).read(), cmd
    with contextlib.redirect_stdout(io.StringIO()) as out, \
            contextlib.redirect_stderr(io.StringIO()) as err:
        assert cli.main(["--help"]) == 0
        assert cli.main(["no-such-command"]) == 2
    assert all(c in out.getvalue() for c in cli.COMMANDS)
    assert "no command 'no-such-command'" in err.getvalue()


def test_launcher():
    """The launcher works under -I from another directory, as a farm engine runs it."""
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(paths.command("check") + ["--help"], cwd=td,
                           capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.startswith("usage: inkmap check"), r.stderr
        r = subprocess.run([sys.executable, "-I", os.path.join(paths.REPO, "bin", "inkmap"),
                            "--version"], cwd=td, capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.startswith("inkmap "), r.stderr


def test_model_lookup():
    """A model is taken from the work directory when it is there, else from the shipped
    ones; a missing one gives the work path."""
    with tempfile.TemporaryDirectory() as td:
        old = paths.WORK, paths.MODELS
        try:
            paths.WORK, paths.MODELS = os.path.join(td, "w"), os.path.join(td, "m")
            for d in ("w", "m"):
                os.makedirs(os.path.join(td, d, "synth", "model"))
            open(os.path.join(td, "m", "synth", "model", "a.pt"), "w").close()
            assert paths.model("synth", "model", "a.pt") == \
                os.path.join(td, "m", "synth", "model", "a.pt")
            open(os.path.join(td, "w", "synth", "model", "a.pt"), "w").close()
            assert paths.model("synth", "model", "a.pt") == \
                os.path.join(td, "w", "synth", "model", "a.pt")
            assert paths.model("synth/model/none.pt") == \
                os.path.join(td, "w", "synth/model/none.pt")
        finally:
            paths.WORK, paths.MODELS = old


def test_env_names():
    old = {k: os.environ.pop(k, None) for k in ("INKMAP_XYZ", "E11C_XYZ", "E11_XYZ")}
    try:
        assert paths.env("XYZ") is None and paths.env("XYZ", "d") == "d"
        os.environ["E11C_XYZ"] = "old"
        assert paths.env("XYZ") == "old"
        os.environ["INKMAP_XYZ"] = "new"
        assert paths.env("XYZ") == "new"
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_baralign():
    F = Fraction
    a = [(F(0), 60, F(1), False, None, False), (F(1), None, F(1, 2), False, None, False),
         (F(3, 2), None, F(1, 2), False, None, False)]
    k = baralign.key(a)
    assert k == ((F(0), 60, F(1)), (F(1), None, F(1)))      # rests merged
    assert baralign.fmt(k) == "C4/1 r/1"
    ev = baralign.fmt_to_events("C4/1 r/1")
    assert ev == [(F(0), 60, F(1), False), (F(1), None, F(1), False)]
    assert baralign.key([(F(0), None, F(4), False, None, False)]) == ("R",)
    # a reading that lost its second bar: the other bars still pair up
    bars = [((F(0), 60 + i, F(4)),) for i in range(5)]
    idx, cost = baralign.align(bars[:1] + bars[2:], bars)
    assert idx == [0, None, 1, 2, 3] and cost == baralign.GAP


def test_detector_on_a_drawn_staff():
    """The shipped general detector calls the five drawn lines staff and the paper paper
    (skipped when the models or torch are not there)."""
    onnx = paths.model("synth", "model", "unet_det_N_v9gen2.onnx")
    pt = paths.model("synth", "model", "unet_det_N_v9gen2.pt")
    try:
        import cv2  # noqa: F401
        import numpy as np
        import torch
        from inkmap_omr.detector import load_model, predict
    except ImportError as e:
        print("skip test_detector_on_a_drawn_staff:", e)
        return
    path = pt if os.path.exists(pt) else onnx
    if not os.path.exists(path):
        print("skip test_detector_on_a_drawn_staff: no model")
        return
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    gray = np.full((400, 900), 255, np.uint8)
    rows = range(150, 231, 20)                       # staff space 20 px
    for y in rows:
        gray[y:y + 2, 60:840] = 0
    cls, conf = predict(load_model(path, fine=True), gray, norm=True, conf=True)
    assert cls.shape == gray.shape and conf.shape == gray.shape
    line = np.concatenate([cls[y:y + 2, 200:700].ravel() for y in rows])
    assert (line == 1).mean() > 0.9, (line == 1).mean()          # class 1 = staff
    assert (cls[20:100] == 0).mean() > 0.99                      # class 0 = paper


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ok")
