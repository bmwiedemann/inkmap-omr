"""inkmap COMMAND [ARGS]: one entry for the modules of this package.

Every command is a module with its own arguments and help text:
`inkmap COMMAND --help`, or the module's docstring for the method and the measured
numbers behind it.
"""
import runpy
import sys

from . import __version__

# command: (module, what it does)
COMMANDS = {
    "detect": ("detect", "class map (which symbol each ink pixel is) of page images"),
    "staves": ("staves_map", "staves and systems of a page from the class map"),
    "survey": ("survey", "what is on each page: systems, staffs, clefs, keys, bars"),
    "read": ("reader_job", "read every staff of a job's pages (a second opinion)"),
    "check": ("check", "flag bars where a reading disagrees with the ink"),
    "ledger": ("ink_ledger", "ink in a bar that the reading does not explain"),
    "adapt": ("reader_adapt", "adapt the reader to one document, without a truth"),
    "adapt-style": ("reader_adapt_style", "measure a document's engraving style"),
    "synth": ("synth_random", "render random music pages with LilyPond"),
    "synth-style": ("synth_style", "old-engraving look for rendered pages"),
    "synth-color": ("synth_color", "exact pixel labels: re-render pages in colours"),
    "synth-noise": ("synth_noise", "non-music ink (dust, stains, show-through)"),
    "detector-train": ("detector_train", "train the pixel detector"),
    "detector-eval": ("detector", "score a detector per symbol on labelled pages"),
    "detector-onnx": ("detector_onnx", "export a detector to ONNX and verify it"),
    "reader-data": ("reader_data", "training strips for the reader"),
    "reader-train": ("reader_train", "train the map reader"),
    "reader-finetune": ("reader_finetune", "fine-tune the reader on real bars"),
    "reader-eval": ("reader_eval", "score the reader (synthetic, real, timing, job)"),
    "reader-real": ("reader_real", "real-scan labels from a project's checked text"),
    "reader-jobreal": ("reader_jobreal", "real-scan labels from a job's readings"),
    "reader-real-report": ("reader_real_report", "summary of real-label files"),
    "reader-tag": ("reader_tag", "image-type tag for the reader (experiment)"),
    "reader-tokens": ("reader_tokens", "self-test of the token round trip"),
    "check-real": ("check_real", "score the detector on real scans with a checked text"),
    "staves-classic": ("staves_classic", "staves by run lengths, without the detector"),
    "staffspace": ("staffspace", "staff space of an image, rescaling"),
    "tag": ("page_tag", "image-type tag for the detector (experiment)"),
}


def usage():
    w = max(map(len, COMMANDS))
    lines = ["usage: inkmap COMMAND [ARGS]    (inkmap COMMAND --help)", "", "commands:"]
    lines += [f"  {c:<{w}}  {h}" for c, (_m, h) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0 if argv else 2
    if argv[0] == "--version":
        print("inkmap", __version__)
        return 0
    if argv[0] not in COMMANDS:
        print(f"inkmap: no command {argv[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    run(argv[0], argv[1:])
    return 0


def run(command, args):
    """Run the command's module as the main module, as `python -m` does: its functions
    live in sys.modules["__main__"] (worker processes find them there) and sys.argv[0]
    is the command, so usage lines say `inkmap COMMAND`."""
    sys.argv = ["inkmap " + command] + list(args)
    runpy._run_module_as_main(__package__ + "." + COMMANDS[command][0], alter_argv=False)


if __name__ == "__main__":
    sys.exit(main())
