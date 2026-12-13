"""Application entry point and composition root."""

import logging

import config

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cancer_dissemination_analysis")


def main() -> None:
    """Wire dependencies and start the application."""
    logger.info("Application entry point initialized.")


if __name__ == "__main__":
    main()
