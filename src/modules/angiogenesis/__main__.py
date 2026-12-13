"""Standalone entry point and composition root for the angiogenesis module.

Run independently via:
    python -m src.modules.angiogenesis

Architectural rule:
    Standalone composition root for running this module independently without
    the web layer (`src/presentation/`). Must never import from sibling modules
    under `src/modules/`.
"""

import logging

import config

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cancer_dissemination_analysis.angiogenesis")


def main() -> None:
    """Wire module dependencies and start the angiogenesis module standalone."""
    logger.info("Angiogenesis module entry point initialized.")


if __name__ == "__main__":
    main()
