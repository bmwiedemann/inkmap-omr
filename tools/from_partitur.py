#!/usr/bin/env python3
"""Mechanical import of the inkmap modules from the scripts of the BWV 248 project.

Usage: from_partitur.py PARTITUR_CHECKOUT COMMIT OUT_DIR

inkmap-omr began as scripts of a score project ("partitur"), where the detector,
checker and reader carried experiment numbers (e11_*, e11c_*).  This tool does the
mechanical part of the move and nothing else:

  1. take the files of TABLE from `git show COMMIT:<scripts>/<old>.py` (the commit,
     not the working tree, so the base is exact),
  2. rename them by TABLE and replace the old module names in the text,
  3. turn the flat sibling imports (`import e11_x`, `from e11_x import ...`, after
     `sys.path.insert(0, HERE)`) into package imports (`from . import x`).

OUT_DIR gets src/inkmap_omr/<new>.py and tests/<new>.py.  Everything else in this
repository (paths.py, baralign.py, synth_render.py, the command line, and the edits
that remove project paths) was done by hand on top of this output.

To carry a later fix over: run this for the base commit and for the new commit into
two scratch directories and apply the diff between them to this repository.  The base
commit is recorded in ORIGIN at the top of the repository.

Deterministic: the same commit gives the same bytes.
"""
import os
import re
import subprocess
import sys

SCRIPTS = "BWV248/gemeinfrei/scripts"

# old module -> new module (package inkmap_omr)
TABLE = {
    "e11_symbol_eval": "detector",
    "e11_train_detector": "detector_train",
    "e11_onnx": "detector_onnx",
    "e11_staves": "staves_map",
    "staves": "staves_classic",
    "staffspace": "staffspace",
    "e11_tag": "page_tag",
    "e11c_tag": "reader_tag",
    "synth_random": "synth_random",
    "synth_style": "synth_style",
    "e11_color": "synth_color",
    "e11_noise": "synth_noise",
    "e11_homr_check": "check",
    "e11_real_eval": "check_real",
    "e11_ink_ledger": "ink_ledger",
    "e11c_tokens": "reader_tokens",
    "e11c_model": "reader_model",
    "e11c_data": "reader_data",
    "e11c_train": "reader_train",
    "e11c_finetune": "reader_finetune",
    "e11c_eval": "reader_eval",
    "e11c_jobread": "reader_job",
    "e11c_survey": "survey",
    "e11c_adapt": "reader_adapt",
    "e11c_adapt_style": "reader_adapt_style",
    "e11c_real": "reader_real",
    "e11c_jobreal": "reader_jobreal",
    "e11c_real_report": "reader_real_report",
}
TESTS = {
    "test_e11_manifest": "test_check_manifest",
    "test_e11_ink_ledger": "test_ink_ledger",
}
PKG = "inkmap_omr"

# old names that are safe to replace wherever they stand as a whole word (they are not
# ordinary words); "staves" is a common variable name, so it is replaced only as the
# file name "staves.py"
WORDS = {o: n for o, n in TABLE.items() if o != n and o != "staves"}
WORDS.update(TESTS)
WORD_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(
    sorted(map(re.escape, WORDS), key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
MODS = "|".join(sorted(map(re.escape, set(TABLE.values())), key=len, reverse=True))
IMPORT_RE = re.compile(r"^(\s*)import (" + MODS + r")( as \w+)?(\s*#.*)?$")
FROM_RE = re.compile(r"^(\s*)from (" + MODS + r") import ")
PATH_RE = re.compile(r"^sys\.path\.insert\(0, HERE\)\s*$")


def rewrite(text, test=False):
    out = []
    for line in text.split("\n"):
        line = WORD_RE.sub(lambda m: WORDS[m.group(1)], line)
        line = re.sub(r"(?<![A-Za-z0-9_])staves\.py(?![A-Za-z0-9_])", "staves_classic.py", line)
        if PATH_RE.match(line):
            if not test:
                continue                      # the package needs no path entry
            line = 'sys.path.insert(0, os.path.join(HERE, "..", "src"))'
        m = IMPORT_RE.match(line)
        if m:
            ind, mod, alias, rest = m.group(1), m.group(2), m.group(3) or "", m.group(4) or ""
            line = f"{ind}from {PKG if test else '.'} import {mod}{alias}{rest}"
        else:
            m = FROM_RE.match(line)
            if m:
                dot = f"{PKG}." if test else "."
                line = f"{m.group(1)}from {dot}{m.group(2)} import " + line[m.end():]
        out.append(line)
    return "\n".join(out)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__.split("\n\n")[1])
    partitur, commit, outdir = sys.argv[1:]
    for table, sub, test in ((TABLE, os.path.join("src", PKG), False), (TESTS, "tests", True)):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
        for old in sorted(table):
            text = subprocess.run(
                ["git", "-C", partitur, "show", f"{commit}:{SCRIPTS}/{old}.py"],
                check=True, capture_output=True).stdout.decode("utf-8")
            with open(os.path.join(outdir, sub, table[old] + ".py"), "w", encoding="utf-8",
                      newline="\n") as f:
                f.write(rewrite(text, test))
    print(len(TABLE), "modules,", len(TESTS), "tests from", commit)


if __name__ == "__main__":
    main()
