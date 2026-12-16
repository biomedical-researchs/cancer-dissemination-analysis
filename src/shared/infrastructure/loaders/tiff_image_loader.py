"""TIFF and 2D image file loader implementing `ImageLoaderInterface`.

Why this adapter exists:
    Microscopes save zebrafish images in two common ways: one multi-channel
    `.tif` stack (for example `[Brightfield, Vasculature, Tumor]`), or one 2D
    file per channel. This adapter reads both and returns clean, aligned 2D
    NumPy arrays in a `MultichannelFishImage`.

Missing channels:
    The vessel channel and the tumor channel are each optional. When the
    caller does not ask for one (channel index or path is None), we set it to
    None in the result. At least one of them must be present.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile

from src.shared.domain.models import MultichannelFishImage
from src.shared.dtos import ImageSourceDTO
from src.shared.interfaces.image_loader import ImageLoaderInterface


class TiffImageLoader(ImageLoaderInterface):
    """Load zebrafish channels from a multi-channel TIFF stack or separate files."""

    @staticmethod
    def _read_raw_file(path_like: Path | str) -> np.ndarray:
        """Read a TIFF or standard image file from disk."""
        path = Path(path_like)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        suffix = path.suffix.lower()
        if suffix in {".tif", ".tiff"}:
            return np.asarray(tifffile.imread(str(path)))

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not decode image file: {path}")
        return np.asarray(image)

    @staticmethod
    def _to_2d_channel(array: np.ndarray, label: str) -> np.ndarray:
        """Convert a loaded single-channel file to a strict 2D array."""
        arr = np.squeeze(np.asarray(array))
        if arr.ndim == 2:
            return arr
        if arr.ndim == 3 and arr.shape[2] in {3, 4}:
            # Grayscale images saved as RGB/BGR become one 2D plane.
            return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        raise ValueError(
            f"Expected a 2D image for {label}, but loaded shape {array.shape}."
        )

    @staticmethod
    def _extract_channel_from_stack(
        stack: np.ndarray,
        channel_index: int,
        label: str,
    ) -> np.ndarray:
        """Slice one 2D channel out of a `(C, H, W)` or `(H, W, C)` stack."""
        arr = np.squeeze(np.asarray(stack))
        if arr.ndim != 3:
            raise ValueError(
                f"Expected a 3D multi-channel stack, but loaded shape {stack.shape}."
            )

        # ImageJ stacks use (C, H, W). RGB-style TIFFs may use (H, W, C).
        if arr.shape[0] <= 8 and arr.shape[1] > 8 and arr.shape[2] > 8:
            num_channels = arr.shape[0]
            if channel_index >= num_channels:
                raise IndexError(
                    f"Requested {label} channel {channel_index}, but stack has "
                    f"only {num_channels} channels with shape {arr.shape}."
                )
            return arr[channel_index, :, :]

        if arr.shape[2] <= 8 and arr.shape[0] > 8 and arr.shape[1] > 8:
            num_channels = arr.shape[2]
            if channel_index >= num_channels:
                raise IndexError(
                    f"Requested {label} channel {channel_index}, but stack has "
                    f"only {num_channels} channels with shape {arr.shape}."
                )
            return arr[:, :, channel_index]

        raise ValueError(
            f"Could not determine channel axis for stack with shape {arr.shape}."
        )

    def _load_from_stack(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None,
    ) -> MultichannelFishImage:
        """Read one stack file and slice out the requested channels."""
        assert source.stack_path is not None
        stack = self._read_raw_file(source.stack_path)
        brightfield = self._extract_channel_from_stack(
            stack, source.brightfield_channel, "brightfield"
        )
        vasculature = (
            self._extract_channel_from_stack(
                stack, source.vasculature_channel, "vasculature"
            )
            if source.vasculature_channel is not None
            else None
        )
        tumor = (
            self._extract_channel_from_stack(stack, source.tumor_channel, "tumor")
            if source.tumor_channel is not None
            else None
        )
        return MultichannelFishImage(
            brightfield=brightfield,
            vasculature=vasculature,
            tumor=tumor,
            pixel_size_um=pixel_size_um,
        )

    def _load_from_separate_files(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None,
    ) -> MultichannelFishImage:
        """Read one 2D file per channel."""
        assert source.brightfield_path is not None
        brightfield = self._to_2d_channel(
            self._read_raw_file(source.brightfield_path), "brightfield"
        )
        vasculature = (
            self._to_2d_channel(
                self._read_raw_file(source.vasculature_path), "vasculature"
            )
            if source.vasculature_path is not None
            else None
        )
        tumor = (
            self._to_2d_channel(self._read_raw_file(source.tumor_path), "tumor")
            if source.tumor_path is not None
            else None
        )
        return MultichannelFishImage(
            brightfield=brightfield,
            vasculature=vasculature,
            tumor=tumor,
            pixel_size_um=pixel_size_um,
        )

    def load(
        self,
        source: ImageSourceDTO,
        pixel_size_um: float | None = None,
    ) -> MultichannelFishImage:
        """Load brightfield plus the optional vessel and tumor channels."""
        if source.stack_path is not None:
            return self._load_from_stack(source, pixel_size_um)
        return self._load_from_separate_files(source, pixel_size_um)
