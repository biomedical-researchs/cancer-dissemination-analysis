"""Data Transfer Objects (DTOs) crossing the dissemination Application boundary.

`ImageSourceDTO` lives in `src.shared.dtos` and is re-exported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from src.shared.dtos import ImageSourceDTO

if TYPE_CHECKING:
    from src.modules.dissemination.domain.models import (
        DisseminationResult,
        PrimaryZone,
    )
    from src.shared.domain.models import AnatomyMask, MultichannelFishImage

__all__ = [
    "AnalyzeDisseminationRequest",
    "AnalyzeDisseminationResponse",
    "DisseminationConfigDTO",
    "DisseminationExportBundleDTO",
    "DisseminationMetricsDTO",
    "ExportArtifactsDTO",
    "ImageSourceDTO",
]


@dataclass(frozen=True)
class DisseminationConfigDTO:
    """Scientific rules for one dissemination run (no implementation knobs).

    - `primary_zone_expansion_ratio = 0.15`: grow the yolk by 15% of its
      equivalent radius; tumor inside counts as primary.
    - `clip_primary_zone_to_body = True`: keep the zone inside the fish.
    - `min_focus_px = 4`: smallest red focus outside the zone that counts.
    - `dissemination_cell_threshold = 10`: >= 10 foci means "disseminated".
    - `pixel_size_um = None`: optional micrometers per pixel for _um outputs.
    - `correct_vessel_crosstalk = True`: when a vessel channel exists, remove
      its bleed-through from the tumor channel before segmenting.
    """

    primary_zone_expansion_ratio: float = 0.15
    clip_primary_zone_to_body: bool = True
    min_focus_px: int = 4
    dissemination_cell_threshold: int = 10
    pixel_size_um: float | None = None
    correct_vessel_crosstalk: bool = True

    def __post_init__(self) -> None:
        if self.primary_zone_expansion_ratio < 0:
            raise ValueError("primary_zone_expansion_ratio must be >= 0.")
        if self.min_focus_px < 1:
            raise ValueError("min_focus_px must be >= 1.")
        if self.dissemination_cell_threshold < 1:
            raise ValueError("dissemination_cell_threshold must be >= 1.")
        if self.pixel_size_um is not None and self.pixel_size_um <= 0:
            raise ValueError("pixel_size_um must be > 0 when provided.")


@dataclass(frozen=True)
class AnalyzeDisseminationRequest:
    """Top-level input passed from CLI, orchestrator or UI."""

    fish_id: str
    image_source: ImageSourceDTO
    config: DisseminationConfigDTO = field(default_factory=DisseminationConfigDTO)
    output_dir: Path | str | None = None

    def __post_init__(self) -> None:
        clean_id = self.fish_id.strip()
        if not clean_id:
            raise ValueError("fish_id must be a non-empty string.")
        object.__setattr__(self, "fish_id", clean_id)


@dataclass(frozen=True)
class DisseminationMetricsDTO:
    """The four locked dissemination metrics."""

    disseminated_cell_count: int
    has_dissemination: bool
    dissemination_status: str
    disseminated_area_px: int
    disseminated_area_um2: float | None
    primary_tumor_area_px: int
    disseminated_to_primary_ratio: float | None
    mean_dissemination_distance_px: float | None
    max_dissemination_distance_px: float | None
    mean_dissemination_distance_um: float | None
    max_dissemination_distance_um: float | None


@dataclass(frozen=True)
class ExportArtifactsDTO:
    """Paths written by an exporter (None for memory-only runs).

    `layer_paths` (layer name -> PNG/JSON) is filled only by the web UI exporter.
    """

    csv_path: Path | None = None
    overlay_png_path: Path | None = None
    layer_paths: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class DisseminationExportBundleDTO:
    """Everything the exporter needs to write the CSV row and QA overlay."""

    request: AnalyzeDisseminationRequest
    fish_image: MultichannelFishImage
    anatomy: AnatomyMask
    primary_zone: PrimaryZone
    tumor_mask: object  # np.ndarray, whole-fish tumor mask
    result: DisseminationResult
    metrics: DisseminationMetricsDTO
    crosstalk_coefficient: float = 0.0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalyzeDisseminationResponse:
    """Final output returned to Presentation or the orchestrator."""

    fish_id: str
    image_shape: tuple[int, int]
    whole_fish_area_px: int
    yolk_area_px: int
    primary_zone_area_px: int
    primary_zone_dilation_radius_px: int
    tumor_area_px: int
    injection_center_rc: tuple[float, float] | None
    metrics: DisseminationMetricsDTO
    crosstalk_coefficient: float = 0.0
    warnings: tuple[str, ...] = ()
    artifacts: ExportArtifactsDTO = field(default_factory=ExportArtifactsDTO)
