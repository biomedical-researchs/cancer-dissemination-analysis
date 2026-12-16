"""Top-level entry point for the project (temporary placeholder).

Phase 1 keeps this file small on purpose. Phase 2 will wire the unified
`AnalyzeSpecimenUseCase` here.

For now, run each feature module on its own:
    python -m src.modules.angiogenesis --input-dir shared/data/xephir --output-dir outputs/run1
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence

import config

logger = logging.getLogger("cancer_dissemination_analysis")


def main(argv: Sequence[str] | None = None) -> int:
    """Set up logging, print a short help message, and exit with success."""
    _ = argv
    logging.basicConfig(
        level=config.LOG_LEVEL,
        format=config.LOG_FORMAT,
        datefmt=config.LOG_DATE_FORMAT,
    )
    print("The unified specimen pipeline arrives in Phase 2.")
    print("Run angiogenesis now with: python -m src.modules.angiogenesis --help")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
