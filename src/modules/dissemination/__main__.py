"""Standalone entry point and composition root for the dissemination module.

Run independently via:
    python -m src.modules.dissemination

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
logger = logging.getLogger("cancer_dissemination_analysis.dissemination")


def main() -> None:
    """Wire module dependencies and start the dissemination module standalone."""
    logger.info("Dissemination module entry point initialized.")


if __name__ == "__main__":
    main()
