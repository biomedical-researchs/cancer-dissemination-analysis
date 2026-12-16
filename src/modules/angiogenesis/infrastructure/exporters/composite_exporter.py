"""Run several exporters in order and merge what they saved.

Used by the web UI so one analysis run writes the usual CSV row and QA
overlay (`CsvOverlayExporter`) and the mask layers (`UiLayerExporter`).
"""

from __future__ import annotations

from collections.abc import Sequence

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)


class CompositeExporter(ResultExporterInterface):
    """Call each exporter and combine their artifact paths into one DTO."""

    def __init__(self, exporters: Sequence[ResultExporterInterface]) -> None:
        self._exporters = tuple(exporters)

    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        csv_path = None
        overlay_png_path = None
        layer_paths = {}
        for exporter in self._exporters:
            artifacts = exporter.export(bundle)
            csv_path = artifacts.csv_path or csv_path
            overlay_png_path = artifacts.overlay_png_path or overlay_png_path
            layer_paths.update(artifacts.layer_paths)
        return ExportArtifactsDTO(
            csv_path=csv_path,
            overlay_png_path=overlay_png_path,
            layer_paths=layer_paths,
        )
