"""Module entrypoint (`python -m reliability_harness`)."""

from __future__ import annotations

import sys

from reliability_harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
