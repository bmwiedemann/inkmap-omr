#!/usr/bin/env python3
"""E11 detector checkpoints as ONNX (fp32), for the checker on farm CPUs.

  detector_onnx.py export CKPT.pt [OUT.onnx]     OUT defaults to CKPT with .onnx
  detector_onnx.py verify CKPT.pt MODEL.onnx PAGE.png...
                                            whole-page logits, torch vs ORT

The export is UNet._forward (no padding branch: the runtime wrapper
detector.OrtUNet pads to a multiple of 16 like UNet.forward), opset
17, dynamic batch/height/width, legacy TorchScript exporter.  The file is
byte-identical between runs (torch 2.15, onnx 1.23); its sha256 goes next to
it (OUT.sha256).  The export needs the `onnx` package, which work/venv does
not have:  PYTHONPATH=~/git/music/work/e16/pylib  (inference needs only
onnxruntime).
"""
import hashlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from . import detector as se  # noqa: E402


class _Raw(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net._forward(x)


def export(ckpt, out=None):
    out = out or os.path.splitext(ckpt)[0] + ".onnx"
    f = _is_v5(ckpt)
    net = se.load_model(ckpt, fine=f) if f else se.load_model(ckpt)
    if net.depth != 5:
        raise SystemExit(f"{ckpt}: depth {net.depth}; OrtUNet pads to 16 (depth 5)")
    torch.onnx.export(_Raw(net).eval(), (torch.zeros(1, 1, 256, 256),), out,
                      input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"input": {0: "n", 2: "h", 3: "w"},
                                    "logits": {0: "n", 2: "h", 3: "w"}})
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    with open(out + ".sha256", "w") as f:
        f.write(f"{h}  {os.path.basename(out)}\n")
    print(out, os.path.getsize(out), "bytes, sha256", h)


def _is_v5(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    k = len(ck.get("classes", se.PIX_CLASSES))
    if k == len(se.PIX_CLASSES_V6):
        return "v6"                   # exported with its own 33 classes
    return k == len(se.PIX_CLASSES_V5)


def verify(ckpt, onnx_path, pages):
    import cv2
    from . import staffspace
    fine = _is_v5(ckpt)
    a, b = se.load_model(ckpt, fine), se.load_model(onnx_path, fine)
    for p in pages:
        g, _ = staffspace.normalize(cv2.imread(p, cv2.IMREAD_GRAYSCALE))
        la, lb = se.predict_logits(a, g), se.predict_logits(b, g)
        d = (la - lb).abs()
        ca, cb = la.argmax(0), lb.argmax(0)
        pa = (torch.softmax(la, 0).max(0)[0] * 255).round()
        pb = (torch.softmax(lb, 0).max(0)[0] * 255).round()
        print(f"{os.path.basename(p)}: max |dlogit| {d.max():.3g}, class "
              f"pixels differ {int((ca != cb).sum())} of {ca.numel()}, "
              f"confidence bytes differ {int((pa != pb).sum())}")


def main(argv):
    torch.set_grad_enabled(False)
    if len(argv) >= 2 and argv[0] == "export":
        export(argv[1], argv[2] if len(argv) > 2 else None)
    elif len(argv) >= 4 and argv[0] == "verify":
        verify(argv[1], argv[2], argv[3:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
