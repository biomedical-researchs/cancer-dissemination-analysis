"""Reads brightfield image files exactly as notebook 03 prepared the training images."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.modules.body_yolk_segmentation.application.interfaces.brightfield_image_loader import IBrightfieldImageLoader
from src.shared.exceptions import InvalidImageError


class PillowBrightfieldImageLoader(IBrightfieldImageLoader):
    """Returns the file's 8-bit pixels unchanged; refuses everything that would need a conversion choice.

    Accepted modes:
        L    8-bit grayscale      -> (H, W) uint8
        RGB  24-bit colour        -> (H, W, 3) uint8 (the training BMPs were 24-bit RGB; the
                                     segmenter applies the same BT.601 luma conversion)
        P    8-bit palette, no transparency -> expanded to (H, W, 3) uint8, as notebook 03's
                                     ``convert("RGB")`` did
    Refused (``InvalidImageError``): 16-/32-bit integer and float images (bit-depth rescaling
    is an unvalidated choice), any alpha channel, 1-bit, CMYK / YCbCr / LAB / HSV,
    multi-page files, unreadable or missing files.
    """

    _REFUSED = {
        "1": "1-bit (binary) images are not brightfield photographs",
        "I;16": "16-bit images are not supported (no validated 16 -> 8-bit conversion)",
        "I;16B": "16-bit images are not supported (no validated 16 -> 8-bit conversion)",
        "I;16L": "16-bit images are not supported (no validated 16 -> 8-bit conversion)",
        "I;16N": "16-bit images are not supported (no validated 16 -> 8-bit conversion)",
        "I": "32-bit integer images are not supported (no validated conversion to 8-bit)",
        "F": "32-bit float images are not supported (no validated conversion to 8-bit)",
        "LA": "images with an alpha channel are not supported (remove transparency explicitly first)",
        "La": "images with an alpha channel are not supported (remove transparency explicitly first)",
        "PA": "images with an alpha channel are not supported (remove transparency explicitly first)",
        "RGBA": "images with an alpha channel are not supported (remove transparency explicitly first)",
        "RGBa": "images with an alpha channel are not supported (remove transparency explicitly first)",
    }

    def load(self, path: str) -> Any:
        if not os.path.isfile(path):
            raise InvalidImageError(f"{path}: file not found")
        try:
            with Image.open(path) as im:
                if getattr(im, "n_frames", 1) > 1:
                    raise InvalidImageError(f"{path}: multi-page / multi-frame image ({im.n_frames} frames); "
                                            "export the single brightfield frame first")
                mode = im.mode
                if mode in self._REFUSED:
                    raise InvalidImageError(f"{path}: mode {mode}: {self._REFUSED[mode]}")
                if mode == "L":
                    return np.array(im, dtype=np.uint8)
                if mode == "RGB":
                    return np.array(im, dtype=np.uint8)
                if mode == "P":
                    if "transparency" in im.info:
                        raise InvalidImageError(f"{path}: palette image with transparency is not supported")
                    return np.array(im.convert("RGB"), dtype=np.uint8)
                raise InvalidImageError(f"{path}: image mode {mode} is not supported; expected 8-bit grayscale (L) "
                                        "or 24-bit RGB")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError(f"{path}: cannot read image ({exc})") from exc
