"""Single dependency-injection wiring point for the dissemination module.

Picks the shared adapters (`TiffImageLoader`, `MonaiAnatomySegmenter`), the
dissemination adapters (`DisseminationTumorSegmenter`, `CsvOverlayExporter` /
`NullExporter`), sets their tuning values, and hands the ready Use Case to
`presentation/cli.py`.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from src.modules.dissemination.application.use_cases.analyze_dissemination import (
    AnalyzeDisseminationUseCase,
)
from src.modules.dissemination.domain.dissemination_calculator import (
    DisseminationCalculator,
)
from src.modules.dissemination.domain.primary_zone_expander import PrimaryZoneExpander
from src.modules.dissemination.infrastructure.exporters.composite_exporter import (
    CompositeExporter,
)
from src.modules.dissemination.infrastructure.exporters.csv_overlay_exporter import (
    CsvOverlayExporter,
)
from src.modules.dissemination.infrastructure.exporters.null_exporter import NullExporter
from src.modules.dissemination.infrastructure.exporters.ui_layer_exporter import (
    UiLayerExporter,
)
from src.modules.dissemination.infrastructure.segmenters.dissemination_tumor_segmenter import (
    DisseminationTumorSegmenter,
)
from src.modules.dissemination.presentation.cli import run_cli
from src.shared.infrastructure.loaders.tiff_image_loader import TiffImageLoader
from src.shared.infrastructure.segmenters.monai_anatomy_segmenter import (
    MonaiAnatomySegmenter,
)


def resolve_default_checkpoint_path() -> Path:
    """Return the single local Model 1 checkpoint: `shared/models/model1_best.pt`."""
    return Path(__file__).resolve().parents[3] / "shared" / "models" / "model1_best.pt"


def build_analyze_dissemination_use_case(
    checkpoint_path: Path | str | None = None,
    device: str | None = None,
    enable_disk_export: bool = True,
    default_output_dir: Path | str | None = None,
    min_tumor_object_px: int = 4,
    segmenter_high_k: float = 5.0,
    segmenter_low_k: float = 3.0,
    segmenter_smoothing_sigma: float = 0.6,
    export_ui_layers: bool = False,
) -> AnalyzeDisseminationUseCase:
    """Wire all concrete adapters into `AnalyzeDisseminationUseCase`."""
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else resolve_default_checkpoint_path()
    exporter = (
        CsvOverlayExporter(default_output_dir=default_output_dir)
        if enable_disk_export
        else NullExporter()
    )
    if export_ui_layers:
        exporter = CompositeExporter([exporter, UiLayerExporter(default_output_dir=default_output_dir)])
    return AnalyzeDisseminationUseCase(
        image_loader=TiffImageLoader(),
        anatomy_segmenter=MonaiAnatomySegmenter(checkpoint_path=ckpt, device=device),
        tumor_segmenter=DisseminationTumorSegmenter(
            min_object_px=min_tumor_object_px,
            high_k=segmenter_high_k,
            low_k=segmenter_low_k,
            smoothing_sigma=segmenter_smoothing_sigma,
        ),
        result_exporter=exporter,
        zone_expander=PrimaryZoneExpander(),
        calculator=DisseminationCalculator(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build the wired Use Case and pass it to the Presentation CLI."""
    failures: list[tuple[str, str]] = []
    run_cli(use_case=build_analyze_dissemination_use_case(enable_disk_export=True), argv=argv,
            failures=failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
