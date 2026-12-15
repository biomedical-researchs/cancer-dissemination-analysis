"""Standalone entry point and composition root for the body / yolk-sac segmentation module.

Run independently via:
    python -m src.modules.body_yolk_segmentation
    python -m src.modules.body_yolk_segmentation --image larva.bmp [more.bmp ...] [--output-dir out/]
        [--model-dir models/body_yolk_segmentation/v2] [--device cpu]

Without arguments only the module is initialised (no third-party imports). With
``--image`` the verified Model 1 (V2; SHA-256 pinned in ``config.py``) segments each
image and writes, at the original resolution, ``<stem>_label.png`` (0/1/2),
``<stem>_whole_body.png``, ``<stem>_yolk.png``, ``<stem>_body_excluding_yolk.png``
(0/255) and ``<stem>_qc.json``. Only 8-bit 190 x 1024 images are accepted.
Training is done in the Colab notebooks under ``notebooks/model1/``, not here.

Architectural rule:
    Standalone composition root for running this module independently without
    the web layer (`src/presentation/`). Must never import from sibling modules
    under `src/modules/`.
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
logger = logging.getLogger("cancer_dissemination_analysis.body_yolk_segmentation")


def build_artifact_spec():
    """The pinned Model 1 artifact from ``config.py``."""
    from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec

    return ModelArtifactSpec(
        checkpoint_sha256=config.MODEL1_CHECKPOINT_SHA256, run_id=config.MODEL1_RUN_ID,
        model_version=config.MODEL1_VERSION, preferred_model=config.MODEL1_PREFERRED_MODEL,
        epoch=config.MODEL1_EPOCH, config_fingerprint=config.MODEL1_CONFIG_FINGERPRINT,
        norm_mean=config.MODEL1_NORM_MEAN, norm_std=config.MODEL1_NORM_STD, pad_divisor=config.MODEL1_PAD_DIVISOR)


def build_input_policy():
    from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy

    return ImageInputPolicy(height=config.MODEL1_INPUT_HEIGHT, width=config.MODEL1_INPUT_WIDTH)


def build_provider(model_dir: Optional[str] = None, device: Optional[str] = None):
    """Verified ``IAnatomicalSegmentationProvider`` (imports torch / MONAI lazily)."""
    from src.modules.body_yolk_segmentation.infrastructure.anatomy_provider_factory import AnatomyProviderFactory

    return AnatomyProviderFactory.create(str(model_dir or config.MODEL1_DIR), build_artifact_spec(),
                                         device or config.MODEL1_DEVICE, policy=build_input_policy())


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Wire module dependencies and start the body / yolk-sac segmentation module standalone."""
    parser = argparse.ArgumentParser(prog="python -m src.modules.body_yolk_segmentation")
    parser.add_argument("--image", nargs="+", help="8-bit grayscale or RGB lateral brightfield image(s), 190 x 1024")
    parser.add_argument("--output-dir", default=str(config.RESULTS_DIR / "body_yolk_segmentation"))
    parser.add_argument("--model-dir", default=str(config.MODEL1_DIR),
                        help="directory with best.pt, preferred_checkpoint.json (and evaluation_summary.json)")
    parser.add_argument("--device", default=config.MODEL1_DEVICE, help="cpu (default) or cuda")
    args = parser.parse_args([] if argv is None else list(argv))
    logger.info("Body / yolk-sac segmentation module entry point initialized.")
    if not args.image:
        return 0

    from src.modules.body_yolk_segmentation.infrastructure.anatomical_mask_writer import AnatomicalMaskWriter
    from src.shared.exceptions import AppBaseError

    try:
        provider = build_provider(args.model_dir, args.device)
    except AppBaseError as exc:
        logger.error("%s", exc)
        return 2
    writer, failures = AnatomicalMaskWriter(), 0
    for path in args.image:
        try:
            seg = provider.segment_file(path)
        except AppBaseError as exc:
            failures += 1
            logger.error("%s", exc)
            continue
        writer.write(seg, args.output_dir)
        for w in seg.warnings:
            logger.warning("%s: [%s] %s: %s", path, w.severity, w.code, w.message)
        logger.info("Segmented %s (%dx%d) -> %s", path, seg.height, seg.width, args.output_dir)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
