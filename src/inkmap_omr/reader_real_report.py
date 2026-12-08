#!/usr/bin/env python3
"""E11c reader: tables for the real-bar fine-tune experiment from the
per-bar files of `reader_eval.py real --out X.json` (X_bars.jsonl).

Per edition and overall, on the bars that are on the page (the reader or
homr read them):
  right       bars the reader has right
  homr        bars homr has right
  in_hw       reader right among the bars homr has wrong
  review rule "mark the bar when reader and homr differ": homr-wrong bars
              marked, homr-right bars marked, wrong bars among the unmarked
  both_wrong  bars both have wrong; same = with the identical wrong reading
              (the bars the rule cannot find)

Usage: reader_real_report.py NAME=bars.jsonl [NAME=bars.jsonl ...] [--json F]
"""
import json
import sys
from collections import Counter, defaultdict

SRCS = ["nba", "bga", "bga2", "rosler", "sibley"]


def table(path):
    S = defaultdict(Counter)
    for line in open(path):
        d = json.loads(line)
        r, h, t = d["reader"], d["homr"], d["truth"]
        if r is None and h is None:
            continue
        for k in (d["src"], "all"):
            s = S[k]
            s["bars"] += 1
            s["right"] += r == t
            s["homr"] += h == t
            if h != t:
                s["hw"] += 1
                s["in_hw"] += r == t
            if h is None:
                continue
            s["h_read"] += 1
            wrong = h != t
            mark = r != h
            s["h_wrong"] += wrong
            s["h_wrong_marked"] += wrong and mark
            s["h_right"] += not wrong
            s["h_right_marked"] += (not wrong) and mark
            s["unmarked"] += not mark
            s["unmarked_wrong"] += (not mark) and wrong
            if wrong and r != t:
                s["both_wrong"] += 1
                s["both_wrong_same"] += r == h
    return {k: dict(v) for k, v in S.items()}


def line(name, s):
    g = lambda k: s.get(k, 0)
    return (f"{name:22s} {g('bars'):5d}  {g('right'):4d} "
            f"{g('right') / max(1, g('bars')):.3f}  homr {g('homr'):4d} "
            f"{g('homr') / max(1, g('bars')):.3f}  in_hw "
            f"{g('in_hw'):3d}/{g('hw'):3d}  rule {g('h_wrong_marked'):3d}/"
            f"{g('h_wrong'):3d}  {g('h_right_marked'):4d}/{g('h_right'):4d} "
            f"{g('h_right_marked') / max(1, g('h_right')):.3f}  left "
            f"{g('unmarked_wrong'):2d}/{g('unmarked'):4d} "
            f"{100 * g('unmarked_wrong') / max(1, g('unmarked')):.2f}%  "
            f"both_wrong {g('both_wrong'):3d} same {g('both_wrong_same'):2d}")


def main():
    args = [x for x in sys.argv[1:] if "=" in x]
    out = {}
    for x in args:
        name, path = x.split("=", 1)
        out[name] = table(path)
    for src in SRCS + ["all"]:
        print(src)
        for name in out:
            if src in out[name]:
                print("  " + line(name, out[name][src]))
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"),
                  indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
