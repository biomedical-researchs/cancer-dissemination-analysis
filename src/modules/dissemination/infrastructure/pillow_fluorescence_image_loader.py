"""Reads one fluorescence image (8- or 16-bit, grayscale or colour) without changing its size."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.modules.dissemination.application.interfaces.fluorescence_image_loader import IFluorescenceImageLoader
from src.shared.exceptions import InvalidImageError

_CHANNEL = {"red": 0, "green": 1, "blue": 2}


class PillowFluorescenceImageLoader(IFluorescenceImageLoader):
    """Grayscale files (8-, 16- or 32-bit) are used as they are; from RGB / RGBA files one channel
    is taken (red by default). The original dtype is kept so saturation can be detected.
    Multi-page files and unreadable files are refused."""

    def load(self, path: str, channel: str = "red") -> Any:
        if not os.path.isfile(path):
            raise InvalidImageError(f"{path}: file not found")
        try:
            with Image.open(path) as im:
                if getattr(im, "n_frames", 1) > 1:
                    raise InvalidImageError(f"{path}: multi-page image ({im.n_frames} frames); export one channel first")
                mode = im.mode
                if mode in ("RGB", "RGBA"):
                    arr = np.array(im)
                    if channel == "gray":
                        raise InvalidImageError(f"{path}: colour image; choose channel red, green or blue")
                    return arr[..., _CHANNEL[channel]].copy()
                if mode == "P":
                    arr = np.array(im.convert("RGB"))
                    return arr[..., _CHANNEL.get(channel, 0)].copy()
                if mode in ("L", "I;16", "I;16B", "I;16L", "I", "F"):
                    arr = np.array(im)
                    if arr.ndim != 2:
                        raise InvalidImageError(f"{path}: expected a single-channel image, got shape {arr.shape}")
                    return arr
                raise InvalidImageError(f"{path}: image mode {mode} is not supported for fluorescence")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError(f"{path}: cannot read image ({exc})") from exc
