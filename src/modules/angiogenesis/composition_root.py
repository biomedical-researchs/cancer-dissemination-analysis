"""Single dependency-injection wiring point for the angiogenesis module.

Why this file exists:
    In Clean Architecture, neither the Use Case nor the CLI creates concrete
    Infrastructure adapters on its own. This file is the one place where we:
        - pick the shared adapters from `src.shared.infrastructure`
          (`TiffImageLoader`, `MonaiAnatomySegmenter`, `AdaptiveTumorSegmenter`),
        - pick the angiogenesis adapters (`TubularVesselSegmenter`,
          `VesselMetricsAdapter`, `CsvOverlayExporter` / `NullExporter`),
        - set their tuning values,
        - wire them into `AnalyzeAngiogenesisUseCase`, and
        - hand the ready Use Case to `presentation/cli.py`.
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
from src.modules.angiogenesis.infrastructure.exporters.composite_exporter import (
    CompositeExporter,
)
from src.modules.angiogenesis.infrastructure.exporters.csv_overlay_exporter import (
    CsvOverlayExporter,
)
from src.modules.angiogenesis.infrastructure.exporters.null_exporter import NullExporter
from src.modules.angiogenesis.infrastructure.exporters.ui_layer_exporter import (
    UiLayerExporter,
)
from src.modules.angiogenesis.infrastructure.metrics.vessel_metrics_adapter import (
    VesselMetricsAdapter,
)
from src.modules.angiogenesis.infrastructure.segmenters.tubular_vessel_segmenter import (
    TubularVesselSegmenter,
)
from src.modules.angiogenesis.presentation.cli import run_cli
from src.shared.infrastructure.loaders.tiff_image_loader import TiffImageLoader
from src.shared.infrastructure.segmenters.adaptive_tumor_segmenter import (
    AdaptiveTumorSegmenter,
)
from src.shared.infrastructure.segmenters.monai_anatomy_segmenter import (
    MonaiAnatomySegmenter,
)


def resolve_default_checkpoint_path() -> Path:
    """Return the single local Model 1 checkpoint: `shared/models/model1_best.pt`."""
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "shared" / "models" / "model1_best.pt"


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
    export_ui_layers: bool = False,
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
    if export_ui_layers:
        # Web UI: also save every mask as a PNG layer for the viewer.
        exporter = CompositeExporter(
            [exporter, UiLayerExporter(default_output_dir=default_output_dir)]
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
    failures: list[tuple[str, str]] = []
    run_cli(use_case=use_case, argv=argv, failures=failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
