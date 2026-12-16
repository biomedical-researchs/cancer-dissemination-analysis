"""Shared domain models for one zebrafish specimen.

Why this file exists:
    Both feature modules (angiogenesis and dissemination) work on the same
    kind of data: aligned microscope channels and a body/yolk anatomy mask.
    Keeping these models here lets the unified pipeline load the image and run
    Model 1 once, then hand the same specimen to every module.

Rule:
    This file uses only the Python standard library and NumPy. It never reads
    files and never imports machine learning or imaging libraries.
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


@dataclass(frozen=True)
class MultichannelFishImage:
    """Aligned 2D channels for one zebrafish sample.

    The brightfield channel is always required. Model 1 needs it.
    The vessel and tumor channels are both optional, but at least one must be
    present:
        - Healthy control fish: `[Brightfield, Vasculature]` (no tumor).
        - Dissemination only:   `[Brightfield, Tumor]` (no vessels).
        - Full XePhIR stack:    `[Brightfield, Vasculature, Tumor]`.
    """

    brightfield: np.ndarray
    vasculature: np.ndarray | None = None
    tumor: np.ndarray | None = None
    pixel_size_um: float | None = None

    def __post_init__(self) -> None:
        bf = _require_2d_array(self.brightfield, "brightfield")
        object.__setattr__(self, "brightfield", bf)

        if self.vasculature is None and self.tumor is None:
            raise ValueError(
                "At least one fluorescence channel (vasculature or tumor) is required."
            )

        if self.vasculature is not None:
            vasc = _require_2d_array(self.vasculature, "vasculature")
            if vasc.shape != bf.shape:
                raise ValueError(
                    f"vasculature shape {vasc.shape} must match brightfield shape {bf.shape}."
                )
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
    def has_vasculature(self) -> bool:
        """Return True when a vessel fluorescence channel is present."""
        return self.vasculature is not None

    @property
    def has_tumor(self) -> bool:
        """Return True when a tumor fluorescence channel is present."""
        return self.tumor is not None


@dataclass(frozen=True)
class AnatomyMask:
    """Binary body and yolk sac masks segmented from the brightfield channel.

    Why we keep body and yolk apart:
        - The yolk sac is the landmark where new tumor-driven vessels sprout.
        - Body plus yolk gives `whole_fish_mask`. It lets us ignore background
          noise and scale bars outside the fish.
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
        """Return the full fish outline (body OR yolk)."""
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
class TumorMask:
    """Segmented tumor pixels inside the whole fish, plus a copy clipped to a region.

    - `whole_fish_tumor_mask`: tumor pixels anywhere inside the fish.
    - `roi_tumor_mask`: tumor pixels inside a chosen region of interest.
      When no region is given, it equals the whole-fish tumor mask.
    """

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
        roi_mask: np.ndarray | None = None,
    ) -> TumorMask:
        """Keep tumor pixels inside the fish, then clip a copy to `roi_mask`.

        If `roi_mask` is None, the region is the whole fish.
        """
        tumor_in_fish = np.logical_and(
            _require_2d_bool_mask(whole_fish_tumor, "whole_fish_tumor"),
            _require_2d_bool_mask(whole_fish_mask, "whole_fish_mask"),
        )
        if roi_mask is None:
            tumor_in_roi = tumor_in_fish.copy()
        else:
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
        """Total tumor pixels across the whole fish."""
        return int(np.count_nonzero(self.whole_fish_tumor_mask))

    @property
    def roi_area_px(self) -> int:
        """Total tumor pixels inside the region of interest."""
        return int(np.count_nonzero(self.roi_tumor_mask))


@dataclass(frozen=True)
class PreparedSpecimen:
    """One loaded fish image plus its Model 1 anatomy mask.

    Why this exists:
        Loading the image and running Model 1 are the slow, shared steps.
        We do them once, store the result here, and pass the same object to
        every feature module.
    """

    fish_image: MultichannelFishImage
    anatomy: AnatomyMask

    def __post_init__(self) -> None:
        if self.fish_image.shape != self.anatomy.shape:
            raise ValueError(
                f"fish_image shape {self.fish_image.shape} must match "
                f"anatomy shape {self.anatomy.shape}."
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Return (height, width) in pixels."""
        return self.fish_image.shape
