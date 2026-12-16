"""Core domain value objects and safety checks for angiogenesis analysis.

Why this file exists:
    These classes hold our images, masks, and final numbers in memory.
    Each class checks its own data on creation (for example, making sure two
    masks have the same height and width) so bad data fails early with a clear
    message instead of producing wrong scientific numbers later.

Clean Architecture rule:
    This file uses only the Python standard library and NumPy. It never touches
    files on disk, deep learning frameworks, or external imaging tools.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _require_2d_array(array: np.ndarray, name: str) -> np.ndarray:
    """Check that an input is a non-empty 2D NumPy array."""
    arr = np.asarray(array)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    return arr


def _require_2d_bool_mask(mask: np.ndarray, name: str) -> np.ndarray:
    """Convert a 2D mask to boolean and check that it is non-empty."""
    arr = _require_2d_array(mask, name)
    return arr.astype(bool, copy=False)


def _require_coord_array(coords: np.ndarray, name: str) -> np.ndarray:
    """Ensure point coordinates have shape (N, 2) storing (row, col) pairs."""
    arr = np.asarray(coords, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}.")
    return arr


@dataclass(frozen=True)
class MultichannelFishImage:
    """Aligned 2D channels for one zebrafish sample.

    The tumor channel is optional so healthy control fish (without cancer) can
    pass through the exact same pipeline.
    """

    brightfield: np.ndarray
    vasculature: np.ndarray
    tumor: np.ndarray | None = None
    pixel_size_um: float | None = None

    def __post_init__(self) -> None:
        bf = _require_2d_array(self.brightfield, "brightfield")
        vasc = _require_2d_array(self.vasculature, "vasculature")
        if vasc.shape != bf.shape:
            raise ValueError(
                f"vasculature shape {vasc.shape} must match brightfield shape {bf.shape}."
            )
        object.__setattr__(self, "brightfield", bf)
        object.__setattr__(self, "vasculature", vasc)

        if self.tumor is not None:
            tum = _require_2d_array(self.tumor, "tumor")
            if tum.shape != bf.shape:
                raise ValueError(
                    f"tumor shape {tum.shape} must match brightfield shape {bf.shape}."
                )
            object.__setattr__(self, "tumor", tum)

        if self.pixel_size_um is not None and self.pixel_size_um <= 0.0:
            raise ValueError(
                f"pixel_size_um must be positive when provided, got {self.pixel_size_um}."
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Return (height, width) in pixels."""
        h, w = self.brightfield.shape
        return int(h), int(w)

    @property
    def has_tumor(self) -> bool:
        """Return True when a tumor fluorescence channel is present."""
        return self.tumor is not None


@dataclass(frozen=True)
class AnatomyMask:
    """Binary body and yolk sac masks segmented from the brightfield channel.

    Why we separate body and yolk:
        - The yolk sac gives us the anatomical landmark where new tumor-induced
          subintestinal blood vessels sprout.
        - Combining body + yolk gives `whole_fish_mask`, which lets us ignore
          microscope background noise and corner scale bars.
    """

    body_mask: np.ndarray
    yolk_mask: np.ndarray

    def __post_init__(self) -> None:
        body = _require_2d_bool_mask(self.body_mask, "body_mask")
        yolk = _require_2d_bool_mask(self.yolk_mask, "yolk_mask")
        if body.shape != yolk.shape:
            raise ValueError(
                f"body_mask shape {body.shape} must match yolk_mask shape {yolk.shape}."
            )
        object.__setattr__(self, "body_mask", body)
        object.__setattr__(self, "yolk_mask", yolk)

    @property
    def whole_fish_mask(self) -> np.ndarray:
        """Return the complete fish silhouette (body union yolk)."""
        return np.logical_or(self.body_mask, self.yolk_mask)

    @property
    def shape(self) -> tuple[int, int]:
        """Return (height, width) in pixels."""
        h, w = self.body_mask.shape
        return int(h), int(w)

    @property
    def body_area_px(self) -> int:
        """Number of pixels in the body mask."""
        return int(np.count_nonzero(self.body_mask))

    @property
    def yolk_area_px(self) -> int:
        """Number of pixels in the yolk mask."""
        return int(np.count_nonzero(self.yolk_mask))

    @property
    def whole_fish_area_px(self) -> int:
        """Number of pixels in the combined whole-fish mask."""
        return int(np.count_nonzero(self.whole_fish_mask))


@dataclass(frozen=True)
class AnalysisRoi:
    """Expanded yolk Region of Interest (ROI) where angiogenesis is measured."""

    mask: np.ndarray
    yolk_area_px: int
    equivalent_yolk_radius_px: float
    dilation_radius_px: int
    expansion_ratio: float
    clipped_to_body: bool

    def __post_init__(self) -> None:
        roi = _require_2d_bool_mask(self.mask, "AnalysisRoi.mask")
        object.__setattr__(self, "mask", roi)
        if self.yolk_area_px < 0:
            raise ValueError("yolk_area_px cannot be negative.")
        if self.equivalent_yolk_radius_px < 0.0:
            raise ValueError("equivalent_yolk_radius_px cannot be negative.")
        if self.dilation_radius_px < 0:
            raise ValueError("dilation_radius_px cannot be negative.")
        if self.expansion_ratio < 0.0:
            raise ValueError("expansion_ratio cannot be negative.")

    @property
    def area_px(self) -> int:
        """Number of pixels inside the angiogenesis ROI."""
        return int(np.count_nonzero(self.mask))


@dataclass(frozen=True)
class VesselMask:
    """Segmented blood vessels inside the whole fish and clipped to the ROI."""

    whole_fish_vessel_mask: np.ndarray
    roi_vessel_mask: np.ndarray

    def __post_init__(self) -> None:
        full_mask = _require_2d_bool_mask(
            self.whole_fish_vessel_mask, "whole_fish_vessel_mask"
        )
        roi_mask = _require_2d_bool_mask(self.roi_vessel_mask, "roi_vessel_mask")
        if full_mask.shape != roi_mask.shape:
            raise ValueError(
                "whole_fish_vessel_mask and roi_vessel_mask must share the same shape."
            )
        object.__setattr__(self, "whole_fish_vessel_mask", full_mask)
        object.__setattr__(self, "roi_vessel_mask", roi_mask)

    @classmethod
    def from_whole_fish_mask(
        cls,
        whole_fish_vessels: np.ndarray,
        whole_fish_mask: np.ndarray,
        roi_mask: np.ndarray,
    ) -> VesselMask:
        """Keep vessels strictly inside the fish and clip a copy to the ROI."""
        vessels_in_fish = np.logical_and(
            _require_2d_bool_mask(whole_fish_vessels, "whole_fish_vessels"),
            _require_2d_bool_mask(whole_fish_mask, "whole_fish_mask"),
        )
        vessels_in_roi = np.logical_and(
            vessels_in_fish,
            _require_2d_bool_mask(roi_mask, "roi_mask"),
        )
        return cls(
            whole_fish_vessel_mask=vessels_in_fish,
            roi_vessel_mask=vessels_in_roi,
        )

    @property
    def whole_fish_area_px(self) -> int:
        """Total segmented vessel pixels across the whole fish."""
        return int(np.count_nonzero(self.whole_fish_vessel_mask))

    @property
    def roi_area_px(self) -> int:
        """Total segmented vessel pixels inside the angiogenesis ROI."""
        return int(np.count_nonzero(self.roi_vessel_mask))


@dataclass(frozen=True)
class TumorMask:
    """Segmented tumor mass inside the whole fish and clipped to the ROI."""

    whole_fish_tumor_mask: np.ndarray
    roi_tumor_mask: np.ndarray

    def __post_init__(self) -> None:
        full_mask = _require_2d_bool_mask(
            self.whole_fish_tumor_mask, "whole_fish_tumor_mask"
        )
        roi_mask = _require_2d_bool_mask(self.roi_tumor_mask, "roi_tumor_mask")
        if full_mask.shape != roi_mask.shape:
            raise ValueError(
                "whole_fish_tumor_mask and roi_tumor_mask must share the same shape."
            )
        object.__setattr__(self, "whole_fish_tumor_mask", full_mask)
        object.__setattr__(self, "roi_tumor_mask", roi_mask)

    @classmethod
    def from_whole_fish_mask(
        cls,
        whole_fish_tumor: np.ndarray,
        whole_fish_mask: np.ndarray,
        roi_mask: np.ndarray,
    ) -> TumorMask:
        """Keep tumor pixels strictly inside the fish and clip a copy to the ROI."""
        tumor_in_fish = np.logical_and(
            _require_2d_bool_mask(whole_fish_tumor, "whole_fish_tumor"),
            _require_2d_bool_mask(whole_fish_mask, "whole_fish_mask"),
        )
        tumor_in_roi = np.logical_and(
            tumor_in_fish,
            _require_2d_bool_mask(roi_mask, "roi_mask"),
        )
        return cls(
            whole_fish_tumor_mask=tumor_in_fish,
            roi_tumor_mask=tumor_in_roi,
        )

    @property
    def whole_fish_area_px(self) -> int:
        """Total segmented tumor pixels across the whole fish."""
        return int(np.count_nonzero(self.whole_fish_tumor_mask))

    @property
    def roi_area_px(self) -> int:
        """Total segmented tumor pixels inside the angiogenesis ROI."""
        return int(np.count_nonzero(self.roi_tumor_mask))


@dataclass(frozen=True)
class VesselTopologyResult:
    """Vessel density, skeleton length, branching, and sprout measurements.

    Also carries the binary skeleton and point coordinates so visual QA overlays
    can draw exact branch junctions and sprout tips without recomputing them.
    """

    vessel_density: float
    total_vessel_length_px: float
    total_vessel_length_um: float | None
    branch_point_count: int
    sprout_endpoint_count: int
    tumor_directed_sprout_count: int | None
    skeleton_mask: np.ndarray
    branch_point_coords: np.ndarray
    sprout_endpoint_coords: np.ndarray
    tumor_directed_endpoint_coords: np.ndarray

    def __post_init__(self) -> None:
        if not (0.0 <= self.vessel_density <= 1.0):
            raise ValueError(
                f"vessel_density must be in [0, 1], got {self.vessel_density}."
            )
        if self.total_vessel_length_px < 0.0:
            raise ValueError("total_vessel_length_px cannot be negative.")
        if self.total_vessel_length_um is not None and self.total_vessel_length_um < 0.0:
            raise ValueError("total_vessel_length_um cannot be negative.")
        if self.branch_point_count < 0:
            raise ValueError("branch_point_count cannot be negative.")
        if self.sprout_endpoint_count < 0:
            raise ValueError("sprout_endpoint_count cannot be negative.")
        if self.tumor_directed_sprout_count is not None:
            if not (0 <= self.tumor_directed_sprout_count <= self.sprout_endpoint_count):
                raise ValueError(
                    "tumor_directed_sprout_count must be between 0 and sprout_endpoint_count."
                )

        skel = _require_2d_bool_mask(self.skeleton_mask, "skeleton_mask")
        bp = _require_coord_array(self.branch_point_coords, "branch_point_coords")
        ep = _require_coord_array(self.sprout_endpoint_coords, "sprout_endpoint_coords")
        tep = _require_coord_array(
            self.tumor_directed_endpoint_coords, "tumor_directed_endpoint_coords"
        )
        object.__setattr__(self, "skeleton_mask", skel)
        object.__setattr__(self, "branch_point_coords", bp)
        object.__setattr__(self, "sprout_endpoint_coords", ep)
        object.__setattr__(self, "tumor_directed_endpoint_coords", tep)


@dataclass(frozen=True)
class TumorContactResult:
    """Result of measuring how much the ROI tumor touches or overlaps blood vessels."""

    contact_ratio: float | None
    tumor_roi_area_px: int
    contact_vessel_area_px: int
    contact_zone_mask: np.ndarray | None = None
    overlap_mask: np.ndarray | None = None
    warning: str | None = None

    def __post_init__(self) -> None:
        if self.contact_ratio is not None and not (0.0 <= self.contact_ratio <= 1.0):
            raise ValueError(
                f"contact_ratio must be between 0.0 and 1.0, got {self.contact_ratio}."
            )
        if self.tumor_roi_area_px < 0:
            raise ValueError("tumor_roi_area_px cannot be negative.")
        if self.contact_vessel_area_px < 0:
            raise ValueError("contact_vessel_area_px cannot be negative.")
        if self.contact_zone_mask is not None:
            cz = _require_2d_bool_mask(self.contact_zone_mask, "contact_zone_mask")
            object.__setattr__(self, "contact_zone_mask", cz)
        if self.overlap_mask is not None:
            ov = _require_2d_bool_mask(self.overlap_mask, "overlap_mask")
            object.__setattr__(self, "overlap_mask", ov)


@dataclass(frozen=True)
class AngiogenesisMetrics:
    """The 4 core quantitative metrics describing zebrafish angiogenesis.

    1. vessel_density: Fraction of the ROI covered by vessels [0, 1].
    2. total_vessel_length_px (and optional _um): Total centerline length in ROI.
    3. branch_point_count, sprout_endpoint_count, tumor_directed_sprout_count:
       Vascular branching and new sprout tips inside the ROI.
    4. tumor_vessel_contact_ratio: Fraction of the ROI tumor area overlapping
       with or within `contact_margin_px` of a blood vessel [0, 1] (None for
       healthy control fish).
    """

    vessel_density: float
    total_vessel_length_px: float
    total_vessel_length_um: float | None
    branch_point_count: int
    sprout_endpoint_count: int
    tumor_directed_sprout_count: int | None
    tumor_vessel_contact_ratio: float | None

    def __post_init__(self) -> None:
        if not (0.0 <= self.vessel_density <= 1.0):
            raise ValueError(
                f"vessel_density must be between 0.0 and 1.0, got {self.vessel_density}."
            )
        if self.total_vessel_length_px < 0.0:
            raise ValueError("total_vessel_length_px cannot be negative.")
        if self.total_vessel_length_um is not None and self.total_vessel_length_um < 0.0:
            raise ValueError("total_vessel_length_um cannot be negative.")
        if self.branch_point_count < 0:
            raise ValueError("branch_point_count cannot be negative.")
        if self.sprout_endpoint_count < 0:
            raise ValueError("sprout_endpoint_count cannot be negative.")
        if self.tumor_directed_sprout_count is not None:
            if not (0 <= self.tumor_directed_sprout_count <= self.sprout_endpoint_count):
                raise ValueError(
                    "tumor_directed_sprout_count must be between 0 and sprout_endpoint_count."
                )
        if self.tumor_vessel_contact_ratio is not None and not (
            0.0 <= self.tumor_vessel_contact_ratio <= 1.0
        ):
            raise ValueError(
                "tumor_vessel_contact_ratio must be between 0.0 and 1.0, "
                f"got {self.tumor_vessel_contact_ratio}."
            )
