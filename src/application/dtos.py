"""DTOs for the unified specimen pipeline (`AnalyzeSpecimenUseCase`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.modules.angiogenesis.application.dtos import (
    AnalysisConfigDTO,
    AnalyzeAngiogenesisResponse,
)
from src.modules.dissemination.application.dtos import (
    AnalyzeDisseminationResponse,
    DisseminationConfigDTO,
)
from src.shared.dtos import ImageSourceDTO

MODE_BOTH = "both"
MODE_ANGIOGENESIS = "angiogenesis"
MODE_DISSEMINATION = "dissemination"
MODES = (MODE_BOTH, MODE_ANGIOGENESIS, MODE_DISSEMINATION)


@dataclass(frozen=True)
class AnalyzeSpecimenRequest:
    """One fish, which modules to run, and each module's scientific settings.

    `pixel_size_um` is applied to both modules so they report the same units.
    """

    fish_id: str
    image_source: ImageSourceDTO
    mode: str = MODE_BOTH
    angiogenesis_config: AnalysisConfigDTO = field(default_factory=AnalysisConfigDTO)
    dissemination_config: DisseminationConfigDTO = field(default_factory=DisseminationConfigDTO)
    pixel_size_um: float | None = None
    output_dir: Path | str | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got '{self.mode}'.")
        clean_id = self.fish_id.strip()
        if not clean_id:
            raise ValueError("fish_id must be a non-empty string.")
        object.__setattr__(self, "fish_id", clean_id)
        if self.pixel_size_um is not None and self.pixel_size_um <= 0:
            raise ValueError("pixel_size_um must be > 0 when provided.")


@dataclass(frozen=True)
class AnalyzeSpecimenResponse:
    """Both module results for one fish (a module that did not run is None)."""

    fish_id: str
    image_shape: tuple[int, int]
    has_vasculature: bool
    has_tumor: bool
    modules_run: tuple[str, ...]
    angiogenesis: AnalyzeAngiogenesisResponse | None
    dissemination: AnalyzeDisseminationResponse | None
    notes: tuple[str, ...] = ()
    summary_csv_path: Path | None = None
