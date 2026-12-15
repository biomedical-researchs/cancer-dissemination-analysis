"""Application entry point and composition root.

    python main.py
        initialise only (no third-party imports)
    python main.py --image BF.png [BF2.png ...]
        Model 1 (verified V2 checkpoint) -> anatomical masks
    python main.py --image BF.png [...] --fluorescence RED.png [...]
        dissemination analysis of aligned brightfield / red-fluorescence pairs (same order)
    python main.py --synthetic-demo DIR
        writes a labelled SYNTHETIC image pair into DIR/inputs and analyses it into DIR

The composition root is the only place where a producer module (body / yolk-sac
segmentation) is connected to a consumer module (dissemination), through the
shared port ``src.shared.contracts.IAnatomicalSegmentationProvider``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Optional, Sequence

import config

logging.basicConfig(
    level=config.LOG_LEVEL,
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT,
)
logger = logging.getLogger("cancer_dissemination_analysis")
SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION - drawn test images, not biological data"


def build_anatomy_provider(model_dir: Optional[str] = None, device: Optional[str] = None):
    """The verified Model 1 provider; torch / MONAI are imported only here, on demand."""
    from src.modules.body_yolk_segmentation.__main__ import build_provider

    return build_provider(model_dir, device)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python main.py")
    p.add_argument("--image", nargs="+", help="8-bit lateral brightfield image(s), 190 x 1024")
    p.add_argument("--fluorescence", nargs="+", help="red-fluorescence image(s) aligned with --image, same order")
    p.add_argument("--synthetic-demo", metavar="DIR", help="create and analyse a labelled synthetic image pair")
    p.add_argument("--output-dir", help="default: data/test_results/dissemination (or /anatomy without fluorescence)")
    p.add_argument("--model-dir", default=str(config.MODEL1_DIR))
    p.add_argument("--device", default=config.MODEL1_DEVICE)
    p.add_argument("--label", help="text printed on every figure and stored in the results (e.g. experiment id)")
    g = p.add_argument_group("fluorescence detection (defaults: see FluorescenceDetectionSettings)")
    g.add_argument("--channel", default="red", choices=("red", "green", "blue", "gray"))
    g.add_argument("--background", default="outside_body_median",
                   choices=("outside_body_median", "tophat", "gaussian", "none"))
    g.add_argument("--background-radius", type=int, default=25, help="px, for tophat / gaussian")
    g.add_argument("--threshold", default="robust", choices=("robust", "otsu", "fixed"))
    g.add_argument("--threshold-k", type=float, default=5.0, help="robust: median + k x MAD")
    g.add_argument("--fixed-threshold", type=float, default=0.0)
    g.add_argument("--min-threshold", type=float, default=0.0)
    g.add_argument("--opening-radius", type=int, default=0, help="px, binary opening with a square (0 = off)")
    g.add_argument("--min-object-px", type=int, default=5, help="remove fluorescent objects smaller than this")
    g.add_argument("--heatmap-sigma", type=float, default=8.0)
    g.add_argument("--pixel-size-um", type=float, default=config.DISSEMINATION_PIXEL_SIZE_UM,
                   help="VERIFIED micrometres per pixel; omit to report pixels")
    return p


def _run_dissemination(provider, args, images, fluorescence, output_dir: str, label: Optional[str]) -> int:
    import numpy as np
    from PIL import Image

    from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase
    from src.modules.dissemination.application.use_cases.analyze_dissemination import AnalyzeDisseminationUseCase
    from src.modules.dissemination.domain.entities.fluorescence_detection_settings import (
        FluorescenceDetectionSettings,
    )
    from src.modules.dissemination.infrastructure.dissemination_report_writer import DisseminationReportWriter
    from src.modules.dissemination.infrastructure.pillow_fluorescence_image_loader import (
        PillowFluorescenceImageLoader,
    )
    from src.modules.dissemination.infrastructure.scipy_dissemination_quantifier import ScipyDisseminationQuantifier
    from src.modules.dissemination.infrastructure.scipy_fluorescence_detector import ScipyFluorescenceDetector
    from src.shared.exceptions import AppBaseError

    settings = FluorescenceDetectionSettings(
        channel=args.channel, background=args.background, background_radius_px=args.background_radius,
        threshold=args.threshold, threshold_k=args.threshold_k, fixed_threshold=args.fixed_threshold,
        min_threshold=args.min_threshold, opening_radius_px=args.opening_radius, min_object_px=args.min_object_px,
        heatmap_sigma_px=args.heatmap_sigma, pixel_size_um=args.pixel_size_um)
    analyze = AnalyzeDisseminationUseCase(AcquireLarvaAnatomyUseCase(provider), PillowFluorescenceImageLoader(),
                                          ScipyFluorescenceDetector(), ScipyDisseminationQuantifier(), settings)
    writer, rows, failures = DisseminationReportWriter(label), [], 0
    for bf_path, fl_path in zip(images, fluorescence):
        try:
            result = analyze.execute(bf_path, fl_path)
        except AppBaseError as exc:
            failures += 1
            logger.error("%s", exc)
            continue
        with Image.open(bf_path) as im:
            brightfield = np.array(im.convert("L"))
        stem = os.path.splitext(os.path.basename(bf_path))[0]
        paths = writer.write(result, brightfield, settings, output_dir, stem)
        rows.append(writer.csv_row(result, stem))
        m = result.measurement
        for w in result.warnings:
            logger.warning("%s: [%s] %s: %s", stem, w.severity, w.code, w.message)
        pct = "n/a" if m.dissemination_percent is None else f"{m.dissemination_percent:.1f}%"
        logger.info("%s: total %d px, yolk %d px, disseminated %d px (%s), clusters %d -> %s", stem,
                    m.total_fluorescent_area_px, m.yolk_fluorescent_area_px, m.disseminated_fluorescent_area_px, pct,
                    m.cluster_count, paths["summary"])
    if rows:
        csv_path = os.path.join(output_dir, "dissemination_results.csv")
        writer.write_csv(rows, csv_path)
        logger.info("results table: %s", csv_path)
    return 1 if failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Wire dependencies and start the application."""
    parser = _parser()
    args = parser.parse_args([] if argv is None else list(argv))
    logger.info("Application entry point initialized.")
    images, fluorescence, label = args.image, args.fluorescence, args.label

    if args.synthetic_demo:
        if images or fluorescence:
            parser.error("--synthetic-demo cannot be combined with --image / --fluorescence")
        from src.modules.dissemination.infrastructure.synthetic_dissemination_case import SyntheticDisseminationCase

        case = SyntheticDisseminationCase().write(os.path.join(args.synthetic_demo, "inputs"))
        images, fluorescence = [case["brightfield"]], [case["fluorescence"]]
        label = SYNTHETIC_LABEL if not label else f"{SYNTHETIC_LABEL} | {label}"
        args.output_dir = args.output_dir or args.synthetic_demo
        logger.warning("SYNTHETIC DEMONSTRATION: inputs are drawn test images (%s), not biological data",
                       os.path.dirname(case["brightfield"]))
    if not images:
        if fluorescence:
            parser.error("--fluorescence needs --image")
        return 0
    if fluorescence is not None and len(fluorescence) != len(images):
        parser.error(f"{len(images)} --image but {len(fluorescence)} --fluorescence files: give one per image")

    from src.shared.exceptions import AppBaseError

    try:
        provider = build_anatomy_provider(args.model_dir, args.device)
    except AppBaseError as exc:
        logger.error("%s", exc)
        return 2

    if fluorescence:
        out = args.output_dir or str(config.RESULTS_DIR / "dissemination")
        return _run_dissemination(provider, args, images, fluorescence, out, label)

    from src.modules.body_yolk_segmentation.infrastructure.anatomical_mask_writer import AnatomicalMaskWriter
    from src.modules.dissemination.application.use_cases.acquire_larva_anatomy import AcquireLarvaAnatomyUseCase

    out = args.output_dir or str(config.RESULTS_DIR / "anatomy")
    acquire, writer, failures = AcquireLarvaAnatomyUseCase(provider), AnatomicalMaskWriter(), 0
    for path in images:
        try:
            seg = acquire.execute(path)
        except AppBaseError as exc:
            failures += 1
            logger.error("%s", exc)
            continue
        writer.write(seg, out)
        for w in seg.warnings:
            logger.warning("%s: [%s] %s: %s", path, w.severity, w.code, w.message)
        logger.info("Anatomy of %s -> %s", path, out)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
