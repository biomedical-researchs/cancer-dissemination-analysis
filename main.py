"""Unified entry point: analyze angiogenesis and dissemination on the same fish.

The image is read once and Model 1 runs once per fish (`AnalyzeSpecimenUseCase`).
Then each module runs on the shared `PreparedSpecimen`.

Examples (from the repository root):
    venv/bin/python main.py --input-dir shared/data/xephir --output-dir outputs/run1
    venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_4dpi.tif --mode dissemination
    venv/bin/python main.py --stack shared/data/xephir/xephir_mdamb231_1dpi.tif --no-tumor \
        --fish-id xephir_mdamb231_1dpi_healthy_ctrl --output-dir outputs/run1

Outputs in --output-dir:
    angiogenesis_metrics.csv, <fish>_qa_overlay.png            (angiogenesis)
    dissemination_metrics.csv, <fish>_dissemination_qa.png     (dissemination)
    specimen_summary.csv                                        (both, one row per fish)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import config
from src.application.dtos import MODES, AnalyzeSpecimenRequest, AnalyzeSpecimenResponse
from src.application.use_cases.analyze_specimen import AnalyzeSpecimenUseCase
from src.infrastructure.specimen_summary_csv_exporter import SpecimenSummaryCsvExporter
from src.modules.angiogenesis.application.dtos import AnalysisConfigDTO
from src.modules.angiogenesis.composition_root import build_analyze_angiogenesis_use_case
from src.modules.dissemination.application.dtos import DisseminationConfigDTO
from src.modules.dissemination.composition_root import build_analyze_dissemination_use_case
from src.shared.dtos import ImageSourceDTO
from src.shared.infrastructure.loaders.tiff_image_loader import TiffImageLoader
from src.shared.infrastructure.segmenters.monai_anatomy_segmenter import MonaiAnatomySegmenter

logger = logging.getLogger("cancer_dissemination_analysis")


def build_analyze_specimen_use_case(device: str | None = None) -> AnalyzeSpecimenUseCase:
    """Composition root for the unified pipeline: one loader, one Model 1."""
    return AnalyzeSpecimenUseCase(
        image_loader=TiffImageLoader(),
        anatomy_segmenter=MonaiAnatomySegmenter(checkpoint_path=config.DEFAULT_MODEL1_PATH, device=device),
        angiogenesis_use_case=build_analyze_angiogenesis_use_case(device=device, enable_disk_export=True),
        dissemination_use_case=build_analyze_dissemination_use_case(device=device, enable_disk_export=True),
        summary_exporter=SpecimenSummaryCsvExporter(),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Run angiogenesis and/or dissemination on zebrafish xenograft stacks.",
    )
    src = p.add_argument_group("Input Images")
    src.add_argument("--stack", nargs="+", type=Path, help="One or more multi-channel .tif stacks.")
    src.add_argument("--input-dir", type=Path, help="Directory of .tif stacks (alphabetical).")
    src.add_argument("--brightfield-path", type=Path, help="2D brightfield file (separate channels).")
    src.add_argument("--vasculature-path", type=Path, help="2D vessel file (separate channels).")
    src.add_argument("--tumor-path", type=Path, help="2D tumor file (separate channels).")

    ch = p.add_argument_group("Channel Mapping")
    ch.add_argument("--brightfield-channel", type=int, default=0)
    ch.add_argument("--vasculature-channel", type=int, default=1, help="-1 = no vessel channel.")
    ch.add_argument("--tumor-channel", type=int, default=2, help="-1 = no tumor channel.")
    ch.add_argument("--no-tumor", action="store_true", help="Healthy control: no tumor channel.")
    ch.add_argument("--no-vessels", action="store_true", help="No vessel channel.")

    run = p.add_argument_group("Run")
    run.add_argument("--mode", choices=MODES, default="both")
    run.add_argument("--fish-id", type=str, default=None)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--pixel-size-um", type=float, default=None, help="Applied to both modules.")
    run.add_argument("--device", type=str, default=None, help="cpu, mps or cuda (default: auto).")

    ang = p.add_argument_group("Angiogenesis")
    ang.add_argument("--yolk-expansion-ratio", type=float, default=0.25)
    ang.add_argument("--contact-margin-px", type=int, default=2)
    ang.add_argument("--tumor-angle-deg", type=float, default=60.0)
    ang.add_argument("--max-tumor-sprout-distance-px", type=float, default=60.0)
    ang.add_argument("--border-exclusion-px", type=int, default=2)

    dis = p.add_argument_group("Dissemination")
    dis.add_argument("--primary-zone-expansion-ratio", type=float, default=0.15)
    dis.add_argument("--min-focus-px", type=int, default=4)
    dis.add_argument("--cell-threshold", type=int, default=10)
    dis.add_argument("--no-crosstalk-correction", action="store_true")
    return p


def build_requests(args: argparse.Namespace) -> list[AnalyzeSpecimenRequest]:
    angio_cfg = AnalysisConfigDTO(
        yolk_expansion_ratio=args.yolk_expansion_ratio,
        border_exclusion_px=args.border_exclusion_px,
        tumor_direction_angle_deg=args.tumor_angle_deg,
        max_tumor_sprout_distance_px=args.max_tumor_sprout_distance_px,
        contact_margin_px=args.contact_margin_px,
    )
    dissem_cfg = DisseminationConfigDTO(
        primary_zone_expansion_ratio=args.primary_zone_expansion_ratio,
        min_focus_px=args.min_focus_px,
        dissemination_cell_threshold=args.cell_threshold,
        correct_vessel_crosstalk=not args.no_crosstalk_correction,
    )
    tumor_ch = None if (args.no_tumor or args.tumor_channel < 0) else args.tumor_channel
    vessel_ch = None if (args.no_vessels or args.vasculature_channel < 0) else args.vasculature_channel

    def req(fish_id: str, source: ImageSourceDTO) -> AnalyzeSpecimenRequest:
        return AnalyzeSpecimenRequest(
            fish_id=fish_id, image_source=source, mode=args.mode,
            angiogenesis_config=angio_cfg, dissemination_config=dissem_cfg,
            pixel_size_um=args.pixel_size_um, output_dir=args.output_dir,
        )

    stacks: list[Path] = list(args.stack or [])
    if args.input_dir:
        if not args.input_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {args.input_dir}")
        stacks += sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    if stacks:
        if args.fish_id and len(stacks) > 1:
            raise ValueError("--fish-id can only be used with a single fish.")
        return [
            req(args.fish_id or s.stem, ImageSourceDTO(
                stack_path=s, brightfield_channel=args.brightfield_channel,
                vasculature_channel=vessel_ch, tumor_channel=tumor_ch))
            for s in stacks
        ]
    if args.brightfield_path:
        source = ImageSourceDTO(
            brightfield_path=args.brightfield_path,
            vasculature_path=None if args.no_vessels else args.vasculature_path,
            tumor_path=None if args.no_tumor else args.tumor_path,
        )
        return [req(args.fish_id or args.brightfield_path.stem, source)]
    raise ValueError("Provide --stack, --input-dir, or --brightfield-path with a channel path.")


def _n(v: float | None, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def format_summary(responses: Sequence[AnalyzeSpecimenResponse]) -> str:
    head = (f"{'Fish ID':<34} | {'Modules':<26} | {'Density':>7} | {'Len(px)':>7} | {'Br':>4} | "
            f"{'ToT':>4} | {'Contact':>7} | {'Foci':>5} | {'Status':<16} | {'Ratio':>6} | {'MaxDist':>7}")
    line = "-" * len(head)
    rows = [line, head, line]
    for r in responses:
        a = r.angiogenesis.metrics if r.angiogenesis else None
        d = r.dissemination.metrics if r.dissemination else None
        rows.append(
            f"{r.fish_id:<34} | {'+'.join(r.modules_run):<26} | "
            f"{_n(a.vessel_density if a else None, 4):>7} | "
            f"{_n(a.total_vessel_length_px if a else None, 0):>7} | "
            f"{(str(a.branch_point_count) if a else '—'):>4} | "
            f"{(str(a.tumor_directed_sprout_count) if a and a.tumor_directed_sprout_count is not None else '—'):>4} | "
            f"{_n(a.tumor_vessel_contact_ratio if a else None):>7} | "
            f"{(str(d.disseminated_cell_count) if d else '—'):>5} | "
            f"{(d.dissemination_status if d else '—'):<16} | "
            f"{_n(d.disseminated_to_primary_ratio if d else None, 2):>6} | "
            f"{_n(d.max_dissemination_distance_px if d else None, 0):>7}"
        )
        rows.extend(f"  [NOTE] {r.fish_id}: {n}" for n in r.notes)
        for module in (r.angiogenesis, r.dissemination):
            if module is not None:
                rows.extend(f"  [WARNING] {r.fish_id}: {w}" for w in module.warnings)
    rows.append(line)
    return "\n".join(rows)


# Errors caused by the input (missing file, wrong channel, mode without its
# channel, unreadable image). Reported per fish so one bad file does not stop a batch.
INPUT_ERRORS = (FileNotFoundError, ValueError, IndexError, OSError)


def main(argv: Sequence[str] | None = None) -> int:
    """Run every fish; return 0 on success, 1 if any fish failed, 2 for bad arguments."""
    logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT, datefmt=config.LOG_DATE_FORMAT)
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        requests = build_requests(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))          # prints usage + message, exits with code 2
    use_case = build_analyze_specimen_use_case(device=args.device)
    responses, failed = [], []
    for request in requests:
        print(f"Analyzing {request.fish_id} (mode: {request.mode})...")
        try:
            responses.append(use_case.execute(request))
        except INPUT_ERRORS as exc:
            failed.append(request.fish_id)
            print(f"  [ERROR] {request.fish_id}: {exc}")
    if responses:
        print(format_summary(responses))
        if responses[-1].summary_csv_path:
            print(f"Specimen summary -> {responses[-1].summary_csv_path}")
    if failed:
        print(f"{len(failed)} fish skipped because of errors: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
