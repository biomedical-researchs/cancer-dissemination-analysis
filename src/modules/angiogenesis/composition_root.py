"""Single dependency-injection wiring point for the angiogenesis module.

Why this file exists:
    In Clean Architecture, neither the Use Case nor the CLI is allowed to create
    concrete Infrastructure adapters on its own. `composition_root.py` is the
    single place where we choose concrete adapters (`TiffImageLoader`,
    `MonaiAnatomySegmenter`, `TubularVesselSegmenter`, `AdaptiveTumorSegmenter`,
    `VesselMetricsAdapter`, and `CsvOverlayExporter` / `NullExporter`), configure
    their implementation tuning parameters, wire them into
    `AnalyzeAngiogenesisUseCase`, and hand the ready Use Case to
    `presentation/cli.py`.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)
from src.modules.angiogenesis.domain.roi_expander import YolkRoiExpander
from src.modules.angiogenesis.domain.tumor_contact import TumorVesselContactCalculator
from src.modules.angiogenesis.infrastructure.exporters.csv_overlay_exporter import (
    CsvOverlayExporter,
)
from src.modules.angiogenesis.infrastructure.exporters.null_exporter import NullExporter
from src.modules.angiogenesis.infrastructure.loaders.tiff_image_loader import (
    TiffImageLoader,
)
from src.modules.angiogenesis.infrastructure.metrics.vessel_metrics_adapter import (
    VesselMetricsAdapter,
)
from src.modules.angiogenesis.infrastructure.segmenters.adaptive_tumor_segmenter import (
    AdaptiveTumorSegmenter,
)
from src.modules.angiogenesis.infrastructure.segmenters.monai_anatomy_segmenter import (
    MonaiAnatomySegmenter,
)
from src.modules.angiogenesis.infrastructure.segmenters.tubular_vessel_segmenter import (
    TubularVesselSegmenter,
)
from src.modules.angiogenesis.presentation.cli import run_cli


def resolve_default_checkpoint_path() -> Path:
    """Locate `shared/models/model1_best.pt` relative to the workspace root."""
    repo_root = Path(__file__).resolve().parents[3]
    primary = repo_root / "shared" / "models" / "model1_best.pt"
    if primary.is_file():
        return primary
    fallback = repo_root / "src" / "shared" / "models" / "model1_best.pt"
    if fallback.is_file():
        return fallback
    return primary


def build_analyze_angiogenesis_use_case(
    checkpoint_path: Path | str | None = None,
    device: str | None = None,
    enable_disk_export: bool = True,
    default_output_dir: Path | str | None = None,
    vessel_filter_method: str = "sato",
    clahe_clip_limit: float = 2.0,
    vessel_sigmas: tuple[float, ...] = (1.0, 2.0, 3.0),
    min_vessel_object_px: int = 16,
    max_vessel_hole_area_px: int = 25,
    min_tumor_object_px: int = 15,
    skeleton_prune_px: int = 5,
) -> AnalyzeAngiogenesisUseCase:
    """Wire all concrete Infrastructure adapters into `AnalyzeAngiogenesisUseCase`."""
    resolved_ckpt = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else resolve_default_checkpoint_path()
    )
    exporter = (
        CsvOverlayExporter(default_output_dir=default_output_dir)
        if enable_disk_export
        else NullExporter()
    )

    return AnalyzeAngiogenesisUseCase(
        image_loader=TiffImageLoader(),
        anatomy_segmenter=MonaiAnatomySegmenter(
            checkpoint_path=resolved_ckpt,
            device=device,
        ),
        vessel_segmenter=TubularVesselSegmenter(
            filter_method=vessel_filter_method,
            clahe_clip_limit=clahe_clip_limit,
            sigmas=vessel_sigmas,
            min_object_px=min_vessel_object_px,
            max_hole_area_px=max_vessel_hole_area_px,
        ),
        tumor_segmenter=AdaptiveTumorSegmenter(
            min_object_px=min_tumor_object_px,
        ),
        vessel_metric_engine=VesselMetricsAdapter(
            skeleton_prune_px=skeleton_prune_px,
        ),
        result_exporter=exporter,
        roi_expander=YolkRoiExpander(),
        contact_calculator=TumorVesselContactCalculator(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build the wired Use Case and pass it to the Presentation CLI."""
    use_case = build_analyze_angiogenesis_use_case(enable_disk_export=True)
    run_cli(use_case=use_case, argv=argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
