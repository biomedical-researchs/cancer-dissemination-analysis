"""No-op exporter for UI or in-memory runs where disk files are not needed."""

from __future__ import annotations

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)


class NullExporter(ResultExporterInterface):
    """Do nothing and perform zero disk I/O."""

    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        """Return empty artifact paths without touching the filesystem."""
        _ = bundle
        return ExportArtifactsDTO(csv_path=None, overlay_png_path=None)
