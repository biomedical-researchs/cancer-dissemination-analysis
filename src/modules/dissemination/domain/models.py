"""Dissemination-only domain value objects and safety checks.

Why this file exists:
    These classes hold the primary zone, the detected foci and the final
    numbers in memory. Each class checks its own data on creation, so bad data
    fails early with a clear message instead of producing wrong numbers later.

Clean Architecture rule:
    This file uses only the Python standard library, NumPy and
    `src.shared.domain`. It never touches files, deep learning frameworks or
    imaging libraries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.shared.domain.models import (
    AnatomyMask,
    MultichannelFishImage,
    PreparedSpecimen,
    TumorMask,
)

__all__ = [
    "AnatomyMask",
    "DisseminatedFocus",
    "DisseminationMetrics",
    "DisseminationResult",
    "MultichannelFishImage",
    "PreparedSpecimen",
    "PrimaryZone",
    "TumorMask",
    "DISSEMINATED",
    "NOT_DISSEMINATED",
]

DISSEMINATED = "disseminated"
NOT_DISSEMINATED = "not_disseminated"


def _require_2d_bool_mask(mask: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    return arr.astype(bool, copy=False)


@dataclass(frozen=True)
class PrimaryZone:
    """The region around the injection site where tumor still counts as primary.

    `mask` is `dilate(yolk, r) & whole_fish_mask`, with
    `r = round(sqrt(yolk_area / pi) * expansion_ratio)`.
    """

    mask: np.ndarray
    yolk_area_px: int
    equivalent_yolk_radius_px: float
    dilation_radius_px: int
    expansion_ratio: float
    clipped_to_body: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "mask", _require_2d_bool_mask(self.mask, "mask"))
        if self.yolk_area_px < 0 or self.dilation_radius_px < 0:
            raise ValueError("yolk_area_px and dilation_radius_px must be >= 0.")
        if self.expansion_ratio < 0:
            raise ValueError("expansion_ratio must be >= 0.")

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass(frozen=True)
class DisseminatedFocus:
    """One 8-connected red focus outside the primary zone."""

    label: int
    area_px: int
    centroid_rc: tuple[float, float]
    distance_px: float

    def __post_init__(self) -> None:
        if self.area_px <= 0:
            raise ValueError("A focus must have a positive area.")
        if self.distance_px < 0:
            raise ValueError("distance_px must be >= 0.")


@dataclass(frozen=True)
class DisseminationMetrics:
    """The four locked dissemination metrics, checked together."""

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

    def __post_init__(self) -> None:
        if self.disseminated_cell_count < 0:
            raise ValueError("disseminated_cell_count must be >= 0.")
        if self.disseminated_area_px < 0 or self.primary_tumor_area_px < 0:
            raise ValueError("Areas must be >= 0.")
        expected = DISSEMINATED if self.has_dissemination else NOT_DISSEMINATED
        if self.dissemination_status != expected:
            raise ValueError(
                f"dissemination_status '{self.dissemination_status}' does not match "
                f"has_dissemination={self.has_dissemination}."
            )
        if self.disseminated_to_primary_ratio is not None and self.disseminated_to_primary_ratio < 0:
            raise ValueError("disseminated_to_primary_ratio must be >= 0.")
        if (self.mean_dissemination_distance_px is None) != (self.max_dissemination_distance_px is None):
            raise ValueError("mean and max distance must both be set or both be None.")
        if (
            self.mean_dissemination_distance_px is not None
            and self.max_dissemination_distance_px is not None
            and self.mean_dissemination_distance_px > self.max_dissemination_distance_px + 1e-9
        ):
            raise ValueError("mean distance cannot exceed max distance.")


@dataclass(frozen=True)
class DisseminationResult:
    """Everything the calculator found, kept for the exporter and the QA overlay."""

    metrics: DisseminationMetrics
    primary_tumor_mask: np.ndarray
    disseminated_mask: np.ndarray
    foci: tuple[DisseminatedFocus, ...]
    injection_center_rc: tuple[float, float] | None
    injection_center_source: str
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        primary = _require_2d_bool_mask(self.primary_tumor_mask, "primary_tumor_mask")
        dissem = _require_2d_bool_mask(self.disseminated_mask, "disseminated_mask")
        if primary.shape != dissem.shape:
            raise ValueError("primary_tumor_mask and disseminated_mask must share a shape.")
        if np.any(primary & dissem):
            raise ValueError("A pixel cannot be both primary and disseminated.")
        object.__setattr__(self, "primary_tumor_mask", primary)
        object.__setattr__(self, "disseminated_mask", dissem)
