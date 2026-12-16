"""No-op exporter for in-memory runs where disk files are not needed."""

from __future__ import annotations

from src.modules.dissemination.application.dtos import (
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)


class NullExporter(DisseminationResultExporterInterface):
    """Do nothing and perform zero disk I/O."""

    def export(self, bundle: DisseminationExportBundleDTO) -> ExportArtifactsDTO:
        _ = bundle
        return ExportArtifactsDTO()
