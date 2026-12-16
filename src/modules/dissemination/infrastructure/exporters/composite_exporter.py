"""Run several dissemination exporters in order and merge what they saved."""

from __future__ import annotations

from collections.abc import Sequence

from src.modules.dissemination.application.dtos import (
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)


class CompositeExporter(DisseminationResultExporterInterface):
    """Call each exporter and combine their artifact paths into one DTO."""

    def __init__(self, exporters: Sequence[DisseminationResultExporterInterface]) -> None:
        self._exporters = tuple(exporters)

    def export(self, bundle: DisseminationExportBundleDTO) -> ExportArtifactsDTO:
        csv_path = overlay = None
        layers: dict = {}
        for exporter in self._exporters:
            art = exporter.export(bundle)
            csv_path = art.csv_path or csv_path
            overlay = art.overlay_png_path or overlay
            layers.update(art.layer_paths)
        return ExportArtifactsDTO(csv_path=csv_path, overlay_png_path=overlay, layer_paths=layers)
