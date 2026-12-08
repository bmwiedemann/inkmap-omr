#!/usr/bin/env python3
"""Start the inkmap command line from this file's path, without installing the package
and under `python -I` (which ignores PYTHONPATH and the script's directory):

    python -I src/inkmap_omr/launch.py COMMAND [ARGS]

bin/inkmap does the same."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inkmap_omr.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
