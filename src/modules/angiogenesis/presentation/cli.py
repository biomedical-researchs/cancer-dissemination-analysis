"""Command-line interface for zebrafish angiogenesis analysis.

Clean Architecture rule:
    This file belongs to the Presentation layer. It knows ONLY about
    `AnalyzeAngiogenesisUseCase` and the plain DTOs in `application/dtos.py`.
    It NEVER imports anything from `application/interfaces/` or `infrastructure/`.
    Concrete dependencies are wired outside in `composition_root.py` and passed
    into `run_cli(use_case, argv)`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.modules.angiogenesis.application.dtos import (
    AnalysisConfigDTO,
    AnalyzeAngiogenesisRequest,
    AnalyzeAngiogenesisResponse,
    ImageSourceDTO,
)
from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create a clear CLI parser for single stacks, directories, or healthy fish."""
    parser = argparse.ArgumentParser(
        prog="angiogenesis-cli",
        description=(
            "Analyze zebrafish tumor angiogenesis or healthy control vasculature "
            "from 3-channel TIFF stacks or separate channel files."
        ),
    )

    source_group = parser.add_argument_group("Input Images")
    source_group.add_argument(
        "--stack",
        nargs="+",
        type=Path,
        default=None,
        help="One or more multi-channel .tif stack files to analyze.",
    )
    source_group.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory of .tif stack files to analyze in alphabetical order.",
    )
    source_group.add_argument(
        "--brightfield-path",
        type=Path,
        default=None,
        help="2D brightfield image path (when using separate channel files).",
    )
    source_group.add_argument(
        "--vasculature-path",
        type=Path,
        default=None,
        help="2D vasculature image path (when using separate channel files).",
    )
    source_group.add_argument(
        "--tumor-path",
        type=Path,
        default=None,
        help="Optional 2D tumor image path (omit for healthy control mode).",
    )

    channel_group = parser.add_argument_group("Channel Mapping")
    channel_group.add_argument(
        "--brightfield-channel",
        type=int,
        default=0,
        help="Brightfield channel index inside --stack (default: 0).",
    )
    channel_group.add_argument(
        "--vasculature-channel",
        type=int,
        default=1,
        help="Vasculature channel index inside --stack (default: 1).",
    )
    channel_group.add_argument(
        "--tumor-channel",
        type=int,
        default=2,
        help=(
            "Tumor channel index inside --stack (default: 2). "
            "Pass -1 or --no-tumor for healthy control fish."
        ),
    )
    channel_group.add_argument(
        "--no-tumor",
        action="store_true",
        help="Run in healthy-control mode without a tumor channel.",
    )

    param_group = parser.add_argument_group("Scientific Parameters")
    param_group.add_argument(
        "--fish-id",
        type=str,
        default=None,
        help="Optional custom fish ID (defaults to input filename stem).",
    )
    param_group.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder to save angiogenesis_metrics.csv and visual QA PNGs.",
    )
    param_group.add_argument(
        "--yolk-expansion-ratio",
        type=float,
        default=0.25,
        help="Fraction of equivalent yolk radius used to expand ROI (default: 0.25).",
    )
    param_group.add_argument(
        "--no-clip-to-body",
        action="store_true",
        help="Do not clip the expanded yolk ROI to whole_fish_mask.",
    )
    param_group.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        help="Optional physical pixel size in micrometers to report length in um.",
    )
    param_group.add_argument(
        "--border-exclusion-px",
        type=int,
        default=2,
        help="Exclude sprout endpoints within N pixels of ROI boundary (default: 2).",
    )
    param_group.add_argument(
        "--tumor-angle-deg",
        type=float,
        default=60.0,
        help="Max angle in degrees for a sprout growing toward tumor (default: 60).",
    )
    param_group.add_argument(
        "--max-tumor-sprout-distance-px",
        type=float,
        default=60.0,
        help=(
            "Max distance in pixels from a sprout tip to the tumor to count "
            "as tumor-directed (default: 60)."
        ),
    )
    param_group.add_argument(
        "--contact-margin-px",
        type=int,
        default=2,
        help=(
            "Contact margin in pixels around ROI blood vessels for tumor "
            "contact ratio (default: 2)."
        ),
    )
    return parser


def _build_requests_from_args(
    args: argparse.Namespace,
) -> list[AnalyzeAngiogenesisRequest]:
    """Turn parsed CLI flags into one or more `AnalyzeAngiogenesisRequest` DTOs."""
    config = AnalysisConfigDTO(
        yolk_expansion_ratio=float(args.yolk_expansion_ratio),
        clip_roi_to_body=not bool(args.no_clip_to_body),
        pixel_size_um=args.pixel_size_um,
        border_exclusion_px=int(args.border_exclusion_px),
        tumor_direction_angle_deg=float(args.tumor_angle_deg),
        max_tumor_sprout_distance_px=float(args.max_tumor_sprout_distance_px),
        contact_margin_px=int(args.contact_margin_px),
    )

    tumor_channel: int | None
    if args.no_tumor or int(args.tumor_channel) < 0:
        tumor_channel = None
    else:
        tumor_channel = int(args.tumor_channel)

    stack_paths: list[Path] = []
    if args.stack:
        stack_paths.extend(Path(p) for p in args.stack)
    if args.input_dir:
        input_dir = Path(args.input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        stack_paths.extend(
            sorted(
                p
                for p in input_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
            )
        )

    if stack_paths:
        if args.fish_id and len(stack_paths) > 1:
            raise ValueError("--fish-id can only be used when analyzing a single fish.")

        requests: list[AnalyzeAngiogenesisRequest] = []
        for stack_path in stack_paths:
            fish_id = args.fish_id if args.fish_id else stack_path.stem
            source = ImageSourceDTO(
                stack_path=stack_path,
                brightfield_channel=int(args.brightfield_channel),
                vasculature_channel=int(args.vasculature_channel),
                tumor_channel=tumor_channel,
            )
            requests.append(
                AnalyzeAngiogenesisRequest(
                    fish_id=fish_id,
                    image_source=source,
                    config=config,
                    output_dir=args.output_dir,
                )
            )
        return requests

    if args.brightfield_path is not None and args.vasculature_path is not None:
        fish_id = args.fish_id if args.fish_id else Path(args.brightfield_path).stem
        tumor_path = None if args.no_tumor else args.tumor_path
        source = ImageSourceDTO(
            brightfield_path=args.brightfield_path,
            vasculature_path=args.vasculature_path,
            tumor_path=tumor_path,
        )
        return [
            AnalyzeAngiogenesisRequest(
                fish_id=fish_id,
                image_source=source,
                config=config,
                output_dir=args.output_dir,
            )
        ]

    raise ValueError(
        "Provide --stack, --input-dir, or both --brightfield-path and --vasculature-path."
    )


def format_summary_table(responses: Sequence[AnalyzeAngiogenesisResponse]) -> str:
    """Format a clean plain-text table showing the 4 metrics for each analyzed fish."""
    header = (
        f"{'Fish ID':<28} | {'Mode':<8} | {'Density':>8} | {'Length(px)':>10} | "
        f"{'Branches':>8} | {'Sprouts':>7} | {'ToTumor':>7} | {'ContactRatio':>12}"
    )
    divider = "-" * len(header)
    lines = [divider, header, divider]

    for resp in responses:
        m = resp.metrics
        mode = "Tumor" if resp.has_tumor_channel else "Healthy"
        to_tumor = (
            str(m.tumor_directed_sprout_count)
            if m.tumor_directed_sprout_count is not None
            else "None"
        )
        contact = (
            f"{m.tumor_vessel_contact_ratio:.4f}"
            if m.tumor_vessel_contact_ratio is not None
            else "None"
        )
        lines.append(
            f"{resp.fish_id:<28} | {mode:<8} | {m.vessel_density:>8.4f} | "
            f"{m.total_vessel_length_px:>10.1f} | {m.branch_point_count:>8d} | "
            f"{m.sprout_endpoint_count:>7d} | {to_tumor:>7} | {contact:>12}"
        )
        for warning in resp.warnings:
            lines.append(f"  [WARNING] {resp.fish_id}: {warning}")

    lines.append(divider)
    return "\n".join(lines)


# Errors caused by the input (missing file, wrong channel, unreadable image).
# They are reported per fish so one bad file does not stop a batch.
INPUT_ERRORS = (FileNotFoundError, ValueError, IndexError, OSError)


def run_cli(
    use_case: AnalyzeAngiogenesisUseCase,
    argv: Sequence[str] | None = None,
    failures: list[tuple[str, str]] | None = None,
) -> list[AnalyzeAngiogenesisResponse]:
    """Parse CLI arguments, execute `use_case`, and print a concise summary table.

    A failing fish is reported and skipped; `failures` (optional) collects
    `(fish_id, message)` for each one.
    """
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        requests = _build_requests_from_args(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))          # prints usage + message, exits with code 2

    failed = failures if failures is not None else []
    responses: list[AnalyzeAngiogenesisResponse] = []
    for req in requests:
        print(f"Analyzing {req.fish_id}...")
        try:
            resp = use_case.execute(req)
        except INPUT_ERRORS as exc:
            failed.append((req.fish_id, str(exc)))
            print(f"  [ERROR] {req.fish_id}: {exc}")
            continue
        responses.append(resp)
        if resp.artifacts.overlay_png_path is not None:
            print(f"  Saved overlay -> {resp.artifacts.overlay_png_path}")

    if responses:
        print(format_summary_table(responses))
    if failed:
        print(f"{len(failed)} fish skipped because of errors: {', '.join(f for f, _ in failed)}")
    if responses and responses[-1].artifacts.csv_path is not None:
        print(f"Metrics CSV -> {responses[-1].artifacts.csv_path}")
    return responses
