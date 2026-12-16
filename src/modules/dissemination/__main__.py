"""Standalone entry point for `python -m src.modules.dissemination`.

This is a placeholder. Phase 2 will wire the real dissemination use case here.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Print a short notice and exit with success."""
    _ = argv
    print("The dissemination module is not built yet. It arrives in Phase 2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
