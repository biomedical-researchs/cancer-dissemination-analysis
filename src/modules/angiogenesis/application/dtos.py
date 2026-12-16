"""Data Transfer Objects (DTOs) crossing the Application layer boundary.

Why this file exists:
    DTOs are simple, read-only data containers that carry inputs into
    `AnalyzeAngiogenesisUseCase` and carry results back out to the CLI or UI.
    Using plain DTOs keeps the Presentation layer completely decoupled from
    internal Domain services and Infrastructure libraries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.modules.angiogenesis.domain.models import (
        AnalysisRoi,
        AnatomyMask,
        MultichannelFishImage,
        TumorContactResult,
        TumorMask,
        VesselMask,
        VesselTopologyResult,
    )


@dataclass(frozen=True)
class ImageSourceDTO:
    """Where to load one zebrafish sample from.

    Supports two convenient input styles:
        1. A single multi-channel `.tif` stack (`stack_path`) with channel indices.
           Set `tumor_channel=None` for a healthy control fish without cancer.
        2. Separate 2D image files (`brightfield_path`, `vasculature_path`, and
           optional `tumor_path`).
    """

    stack_path: Path | str | None = None
    brightfield_channel: int = 0
    vasculature_channel: int = 1
    tumor_channel: int | None = 2
    brightfield_path: Path | str | None = None
    vasculature_path: Path | str | None = None
    tumor_path: Path | str | None = None

    def __post_init__(self) -> None:
        has_stack = self.stack_path is not None
        has_separate = (
            self.brightfield_path is not None or self.vasculature_path is not None
        )
        if has_stack and has_separate:
            raise ValueError(
                "Provide either stack_path OR separate channel paths, not both."
            )
        if not has_stack and (
            self.brightfield_path is None or self.vasculature_path is None
        ):
            raise ValueError(
                "Provide stack_path, or both brightfield_path and vasculature_path."
            )
        if self.brightfield_channel < 0 or self.vasculature_channel < 0:
            raise ValueError("Channel indices must be >= 0.")
        if self.tumor_channel is not None and self.tumor_channel < 0:
            raise ValueError(
                "tumor_channel must be >= 0, or None for a healthy control fish."
            )

    @property
    def expects_tumor(self) -> bool:
        """Return True when the caller requested a tumor channel."""
        if self.stack_path is not None:
            return self.tumor_channel is not None
        return self.tumor_path is not None


@dataclass(frozen=True)
class AnalysisConfigDTO:
    """Algorithm-agnostic scientific rules for one angiogenesis analysis run.

    Defaults match the validated biological rules for lateral zebrafish imaging:
        - `yolk_expansion_ratio = 0.25`: Expand yolk by 25% of its equivalent radius.
        - `clip_roi_to_body = True`: Keep the expanded ROI inside the fish body.
        - `pixel_size_um = None`: Optional physical pixel size in micrometers.
        - `border_exclusion_px = 2`: Ignore cut vessel tips touching the ROI edge.
        - `tumor_direction_angle_deg = 60.0`: Max angle for a sprout pointing at tumor.
        - `max_tumor_sprout_distance_px = 60.0`: Max distance from tip to tumor in pixels.
        - `contact_margin_px = 2`: Capture tumor pixels touching or within 2 px of vessels.
    """

    yolk_expansion_ratio: float = 0.25
    clip_roi_to_body: bool = True
    pixel_size_um: float | None = None
    border_exclusion_px: int = 2
    tumor_direction_angle_deg: float = 60.0
    max_tumor_sprout_distance_px: float = 60.0
    contact_margin_px: int = 2

    def __post_init__(self) -> None:
        if self.yolk_expansion_ratio < 0.0:
            raise ValueError("yolk_expansion_ratio must be >= 0.")
        if self.pixel_size_um is not None and self.pixel_size_um <= 0.0:
            raise ValueError("pixel_size_um must be > 0 when provided.")
        if self.border_exclusion_px < 0:
            raise ValueError("border_exclusion_px must be >= 0.")
        if not (0.0 < self.tumor_direction_angle_deg <= 180.0):
            raise ValueError("tumor_direction_angle_deg must be in (0, 180].")
        if self.max_tumor_sprout_distance_px <= 0.0:
            raise ValueError("max_tumor_sprout_distance_px must be > 0.")
        if self.contact_margin_px < 0:
            raise ValueError("contact_margin_px must be >= 0.")


@dataclass(frozen=True)
class AnalyzeAngiogenesisRequest:
    """Top-level input passed from CLI or UI into `AnalyzeAngiogenesisUseCase`."""

    fish_id: str
    image_source: ImageSourceDTO
    config: AnalysisConfigDTO = field(default_factory=AnalysisConfigDTO)
    output_dir: Path | str | None = None

    def __post_init__(self) -> None:
        clean_id = self.fish_id.strip()
        if not clean_id:
            raise ValueError("fish_id must be a non-empty string.")
        object.__setattr__(self, "fish_id", clean_id)


@dataclass(frozen=True)
class AngiogenesisMetricsDTO:
    """Plain DTO carrying the 4 core angiogenesis metrics across layer boundaries."""

    vessel_density: float
    total_vessel_length_px: float
    total_vessel_length_um: float | None
    branch_point_count: int
    sprout_endpoint_count: int
    tumor_directed_sprout_count: int | None
    tumor_vessel_contact_ratio: float | None


@dataclass(frozen=True)
class ExportArtifactsDTO:
    """Paths of saved CSV and QA overlay files produced by an exporter."""

    csv_path: Path | None = None
    overlay_png_path: Path | None = None


@dataclass(frozen=True)
class AnalysisExportBundleDTO:
    """Complete in-memory package sent to `ResultExporterInterface` at step 7."""

    request: AnalyzeAngiogenesisRequest
    fish_image: MultichannelFishImage
    anatomy: AnatomyMask
    roi: AnalysisRoi
    vessels: VesselMask
    tumor: TumorMask | None
    topology: VesselTopologyResult
    tumor_contact: TumorContactResult
    metrics: AngiogenesisMetricsDTO
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalyzeAngiogenesisResponse:
    """Final output returned by `AnalyzeAngiogenesisUseCase` to Presentation."""

    fish_id: str
    has_tumor_channel: bool
    image_shape: tuple[int, int]
    whole_fish_area_px: int
    body_area_px: int
    yolk_area_px: int
    roi_area_px: int
    equivalent_yolk_radius_px: float
    roi_dilation_radius_px: int
    vessel_roi_area_px: int
    tumor_roi_area_px: int | None
    metrics: AngiogenesisMetricsDTO
    warnings: tuple[str, ...] = ()
    artifacts: ExportArtifactsDTO = field(default_factory=ExportArtifactsDTO)
