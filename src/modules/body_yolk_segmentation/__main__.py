"""Standalone entry point and composition root for the body / yolk-sac segmentation module.

Run independently via:
    python -m src.modules.body_yolk_segmentation
    python -m src.modules.body_yolk_segmentation --checkpoint best.pt --image larva.png --output-dir out/

Without arguments only the module is initialised (no third-party imports). With
``--checkpoint`` and ``--image`` the trained Model 1 is applied to one image and
three PNGs are written at the original resolution: ``<stem>_label.png`` (0/1/2),
``<stem>_whole_body.png`` and ``<stem>_yolk.png`` (0/255). Training is done in
``notebooks/model1/04_model1_training.ipynb`` on a Colab GPU, not here.

Architectural rule:
    Standalone composition root for running this module independently without
    the web layer (`src/presentation/`). Must never import from sibling modules
    under `src/modules/`.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Optional, Sequence

import config

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cancer_dissemination_analysis.body_yolk_segmentation")


def _segment_file(checkpoint: str, image_path: str, output_dir: str) -> None:
    import numpy as np
    from PIL import Image

    from src.modules.body_yolk_segmentation.application.use_cases.segment_body_yolk import SegmentBodyYolkUseCase
    from src.modules.body_yolk_segmentation.infrastructure.monai_body_yolk_segmenter import (
        MonaiBodyYolkSegmenter,
    )

    use_case = SegmentBodyYolkUseCase(MonaiBodyYolkSegmenter.from_checkpoint(checkpoint))
    with Image.open(image_path) as im:
        image = np.asarray(im.convert("RGB") if im.mode not in ("L", "RGB") else im)
    result = use_case.execute(image)
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    Image.fromarray(result.label_map).save(os.path.join(output_dir, f"{stem}_label.png"))
    Image.fromarray(result.whole_body_mask.astype(np.uint8) * 255).save(os.path.join(output_dir, f"{stem}_whole_body.png"))
    Image.fromarray(result.yolk_mask.astype(np.uint8) * 255).save(os.path.join(output_dir, f"{stem}_yolk.png"))
    logger.info("Segmented %s (%dx%d) -> %s", image_path, result.height, result.width, output_dir)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Wire module dependencies and start the body / yolk-sac segmentation module standalone."""
    parser = argparse.ArgumentParser(prog="python -m src.modules.body_yolk_segmentation")
    parser.add_argument("--checkpoint", help="best.pt written by notebook 04")
    parser.add_argument("--image", help="8-bit grayscale or RGB brightfield image of one larva")
    parser.add_argument("--output-dir", default=str(config.RESULTS_DIR / "body_yolk_segmentation"))
    args = parser.parse_args([] if argv is None else list(argv))
    logger.info("Body / yolk-sac segmentation module entry point initialized.")
    if args.checkpoint or args.image:
        if not (args.checkpoint and args.image):
            parser.error("--checkpoint and --image must be given together")
        _segment_file(args.checkpoint, args.image, args.output_dir)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
