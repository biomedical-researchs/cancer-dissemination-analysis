"""Interface for writing the combined one-row-per-fish summary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.application.dtos import AnalyzeSpecimenResponse


class SpecimenSummaryExporterInterface(ABC):
    """Save (or skip) the combined summary row for one fish."""

    @abstractmethod
    def export(self, response: AnalyzeSpecimenResponse, output_dir: Path | str | None) -> Path | None:
        """Write the row and return the CSV path, or None when nothing was written."""
