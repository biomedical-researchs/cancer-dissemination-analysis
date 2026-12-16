"""Interface for saving dissemination metrics and the visual QA overlay."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.modules.dissemination.application.dtos import (
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
)


class DisseminationResultExporterInterface(ABC):
    """Contract for saving or discarding outputs at the end of a run."""

    @abstractmethod
    def export(self, bundle: DisseminationExportBundleDTO) -> ExportArtifactsDTO:
        """Persist results (or no-op) and return paths to any written files."""
