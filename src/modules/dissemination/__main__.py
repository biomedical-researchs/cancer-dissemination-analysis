"""Standalone entry point for `python -m src.modules.dissemination`."""

from __future__ import annotations

import sys

from src.modules.dissemination.composition_root import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
