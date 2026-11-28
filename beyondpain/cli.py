"""CLI entry point for Scared Safe experiments: ``python -m beyondpain p2 <stage> ...``."""
from __future__ import annotations

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["p2"]:
        argv = argv[1:]
    from .p2 import main as p2_main
    return p2_main(argv)


if __name__ == "__main__":
    main()
