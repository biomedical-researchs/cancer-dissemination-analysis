"""Standalone entry point for `python -m src.modules.angiogenesis`."""

from __future__ import annotations

import sys

from src.modules.angiogenesis.composition_root import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))