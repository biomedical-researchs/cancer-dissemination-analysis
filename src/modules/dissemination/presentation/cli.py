"""Command-line interface for zebrafish dissemination analysis.

Clean Architecture rule:
    This file knows ONLY `AnalyzeDisseminationUseCase` and the DTOs. Concrete
    adapters are wired in `composition_root.py` and passed into `run_cli`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.modules.dissemination.application.dtos import (
    AnalyzeDisseminationRequest,
    AnalyzeDisseminationResponse,
    DisseminationConfigDTO,
    ImageSourceDTO,
)
from src.modules.dissemination.application.use_cases.analyze_dissemination import (
    AnalyzeDisseminationUseCase,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dissemination-cli",
        description="Measure how far injected cancer cells spread in zebrafish larvae.",
    )
    src = parser.add_argument_group("Input Images")
    src.add_argument("--stack", nargs="+", type=Path, default=None,
                     help="One or more multi-channel .tif stack files.")
    src.add_argument("--input-dir", type=Path, default=None,
                     help="Directory of .tif stacks, analyzed in alphabetical order.")
    src.add_argument("--brightfield-path", type=Path, default=None,
                     help="2D brightfield image (separate channel files).")
    src.add_argument("--tumor-path", type=Path, default=None,
                     help="2D tumor image (separate channel files).")

    ch = parser.add_argument_group("Channel Mapping")
    ch.add_argument("--brightfield-channel", type=int, default=0,
                    help="Brightfield channel index inside --stack (default: 0).")
    ch.add_argument("--tumor-channel", type=int, default=2,
                    help="Tumor channel index inside --stack (default: 2).")

    sci = parser.add_argument_group("Scientific Parameters")
    sci.add_argument("--fish-id", type=str, default=None,
                     help="Optional fish ID (defaults to the input file name).")
    sci.add_argument("--output-dir", type=Path, default=None,
                     help="Folder for dissemination_metrics.csv and QA PNGs.")
    sci.add_argument("--primary-zone-expansion-ratio", type=float, default=0.15,
                     help="Yolk growth as a fraction of its equivalent radius (default: 0.15).")
    sci.add_argument("--no-clip-to-body", action="store_true",
                     help="Do not clip the primary zone to the fish.")
    sci.add_argument("--min-focus-px", type=int, default=4,
                     help="Smallest red focus outside the primary zone that counts (default: 4).")
    sci.add_argument("--cell-threshold", type=int, default=10,
                     help="Foci count at or above which the fish is 'disseminated' (default: 10).")
    sci.add_argument("--pixel-size-um", type=float, default=None,
                     help="Optional micrometers per pixel for _um outputs.")
    sci.add_argument("--vasculature-channel", type=int, default=1,
                     help="Vessel channel inside --stack, used only to remove its bleed-through "
                          "from the tumor channel (default: 1; -1 = none).")
    sci.add_argument("--no-crosstalk-correction", action="store_true",
                     help="Do not remove vessel bleed-through from the tumor channel.")
    return parser


def build_config(args: argparse.Namespace) -> DisseminationConfigDTO:
    return DisseminationConfigDTO(
        primary_zone_expansion_ratio=float(args.primary_zone_expansion_ratio),
        clip_primary_zone_to_body=not bool(args.no_clip_to_body),
        min_focus_px=int(args.min_focus_px),
        dissemination_cell_threshold=int(args.cell_threshold),
        pixel_size_um=args.pixel_size_um,
        correct_vessel_crosstalk=not bool(args.no_crosstalk_correction),
    )


def _build_requests_from_args(args: argparse.Namespace) -> list[AnalyzeDisseminationRequest]:
    config = build_config(args)
    stacks: list[Path] = list(args.stack or [])
    if args.input_dir:
        if not Path(args.input_dir).is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {args.input_dir}")
        stacks.extend(sorted(p for p in Path(args.input_dir).iterdir()
                             if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}))
    if stacks:
        if args.fish_id and len(stacks) > 1:
            raise ValueError("--fish-id can only be used when analyzing a single fish.")
        return [
            AnalyzeDisseminationRequest(
                fish_id=args.fish_id or p.stem,
                image_source=ImageSourceDTO(
                    stack_path=p,
                    brightfield_channel=int(args.brightfield_channel),
                    vasculature_channel=(None if int(args.vasculature_channel) < 0
                                         else int(args.vasculature_channel)),
                    tumor_channel=int(args.tumor_channel),
                ),
                config=config,
                output_dir=args.output_dir,
            )
            for p in stacks
        ]
    if args.brightfield_path is not None and args.tumor_path is not None:
        return [AnalyzeDisseminationRequest(
            fish_id=args.fish_id or Path(args.brightfield_path).stem,
            image_source=ImageSourceDTO(brightfield_path=args.brightfield_path,
                                        tumor_path=args.tumor_path),
            config=config,
            output_dir=args.output_dir,
        )]
    raise ValueError("Provide --stack, --input-dir, or both --brightfield-path and --tumor-path.")


def _num(v: float | None, digits: int = 1) -> str:
    return "None" if v is None else f"{v:.{digits}f}"


def format_summary_table(responses: Sequence[AnalyzeDisseminationResponse]) -> str:
    header = (f"{'Fish ID':<28} | {'Status':<16} | {'Foci':>5} | {'DissemArea':>10} | "
              f"{'PrimaryArea':>11} | {'Ratio':>7} | {'MeanDist':>8} | {'MaxDist':>8}")
    line = "-" * len(header)
    out = [line, header, line]
    for r in responses:
        m = r.metrics
        out.append(
            f"{r.fish_id:<28} | {m.dissemination_status:<16} | {m.disseminated_cell_count:>5d} | "
            f"{m.disseminated_area_px:>10d} | {m.primary_tumor_area_px:>11d} | "
            f"{_num(m.disseminated_to_primary_ratio, 3):>7} | "
            f"{_num(m.mean_dissemination_distance_px):>8} | {_num(m.max_dissemination_distance_px):>8}"
        )
        out.extend(f"  [WARNING] {r.fish_id}: {w}" for w in r.warnings)
    out.append(line)
    out.append("Distances are in pixels (see the CSV for _um columns when --pixel-size-um is set).")
    return "\n".join(out)


# Errors caused by the input (missing file, wrong channel, unreadable image).
# They are reported per fish so one bad file does not stop a batch.
INPUT_ERRORS = (FileNotFoundError, ValueError, IndexError, OSError)


def run_cli(
    use_case: AnalyzeDisseminationUseCase,
    argv: Sequence[str] | None = None,
    failures: list[tuple[str, str]] | None = None,
) -> list[AnalyzeDisseminationResponse]:
    """Run every request; a failing fish is reported and skipped.

    `failures` (optional) collects `(fish_id, message)` for each skipped fish.
    """
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        requests = _build_requests_from_args(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))          # prints usage + message, exits with code 2
    failed = failures if failures is not None else []
    responses: list[AnalyzeDisseminationResponse] = []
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
