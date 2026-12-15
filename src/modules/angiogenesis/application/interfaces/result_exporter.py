"""Interface for exporting numeric metrics and visual QA overlays."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    ExportArtifactsDTO,
)


class ResultExporterInterface(ABC):
    """Contract for saving or discarding analysis outputs at the end of a run."""

    @abstractmethod
    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        """Persist results (or no-op) and return paths to any written files."""
