"""Application entry point and composition root.

    python main.py
        initialise only (no third-party imports)
    python main.py --image larva.bmp [more.bmp ...] [--output-dir DIR] [--model-dir DIR] [--device cpu]
        Model 1 (verified V2 checkpoint) -> anatomical masks -> dissemination module

The composition root is the only place where a producer module (body / yolk-sac
segmentation) is connected to a consumer module (dissemination), through the
shared port ``src.shared.contracts.IAnatomicalSegmentationProvider``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional, Sequence

import config

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cancer_dissemination_analysis")


def build_anatomy_provider(model_dir: Optional[str] = None, device: Optional[str] = None):
    """The verified Model 1 provider; torch / MONAI are imported only here, on demand."""
    from src.modules.body_yolk_segmentation.__main__ import build_provider

    return build_provider(model_dir, device)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Wire dependencies and start the application."""
    parser = argparse.ArgumentParser(prog="python main.py")
    parser.add_argument("--image", nargs="+", help="8-bit lateral brightfield image(s), 190 x 1024")
    parser.add_argument("--output-dir", default=str(config.RESULTS_DIR / "anatomy"))
    parser.add_argument("--model-dir", default=str(config.MODEL1_DIR))
    parser.add_argument("--device", default=config.MODEL1_DEVICE)
    args = parser.parse_args([] if argv is None else list(argv))
    logger.info("Application entry point initialized.")
    if not args.image:
        return 0

    from src.modules.body_yolk_segmentation.infrastructure.anatomical_mask_writer import AnatomicalMaskWriter
    from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase
    from src.shared.exceptions import AppBaseError

    try:
        provider = build_anatomy_provider(args.model_dir, args.device)
    except AppBaseError as exc:
        logger.error("%s", exc)
        return 2
    acquire, writer, failures = AcquireLarvaAnatomyUseCase(provider), AnatomicalMaskWriter(), 0
    for path in args.image:
        try:
            seg = acquire.execute(path)
        except AppBaseError as exc:
            failures += 1
            logger.error("%s", exc)
            continue
        writer.write(seg, args.output_dir)
        for w in seg.warnings:
            logger.warning("%s: [%s] %s: %s", path, w.severity, w.code, w.message)
        logger.info("Anatomy of %s -> %s", path, args.output_dir)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
