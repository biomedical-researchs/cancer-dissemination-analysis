"""Shared Data Transfer Objects (DTOs) used by every feature module.

Rule: this file uses only the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImageSourceDTO:
    """Where to load one zebrafish sample from.

    Two input styles are supported:
        1. One multi-channel `.tif` stack (`stack_path`) plus channel indices.
        2. Separate 2D image files (`brightfield_path`, `vasculature_path`,
           `tumor_path`).

    Brightfield is always required. Vasculature and tumor are optional, but at
    least one of them must be given:
        - Set `tumor_channel=None` (or leave `tumor_path` empty) for a healthy
          control fish.
        - Set `vasculature_channel=None` (or leave `vasculature_path` empty)
          for a dissemination-only sample without a vessel channel.
    """

    stack_path: Path | str | None = None
    brightfield_channel: int = 0
    vasculature_channel: int | None = 1
    tumor_channel: int | None = 2
    brightfield_path: Path | str | None = None
    vasculature_path: Path | str | None = None
    tumor_path: Path | str | None = None

    def __post_init__(self) -> None:
        has_stack = self.stack_path is not None
        has_separate = (
            self.brightfield_path is not None
            or self.vasculature_path is not None
            or self.tumor_path is not None
        )
        if has_stack and has_separate:
            raise ValueError(
                "Provide either stack_path OR separate channel paths, not both."
            )

        if has_stack:
            if self.brightfield_channel < 0:
                raise ValueError("brightfield_channel must be >= 0.")
            if self.vasculature_channel is not None and self.vasculature_channel < 0:
                raise ValueError(
                    "vasculature_channel must be >= 0, or None when there is no vessel channel."
                )
            if self.tumor_channel is not None and self.tumor_channel < 0:
                raise ValueError(
                    "tumor_channel must be >= 0, or None for a healthy control fish."
                )
        elif self.brightfield_path is None:
            raise ValueError("Provide stack_path, or brightfield_path plus one channel path.")

        if not (self.expects_vasculature or self.expects_tumor):
            raise ValueError(
                "At least one fluorescence channel (vasculature or tumor) is required."
            )

    @property
    def expects_vasculature(self) -> bool:
        """Return True when the caller asked for a vessel channel."""
        if self.stack_path is not None:
            return self.vasculature_channel is not None
        return self.vasculature_path is not None

    @property
    def expects_tumor(self) -> bool:
        """Return True when the caller asked for a tumor channel."""
        if self.stack_path is not None:
            return self.tumor_channel is not None
        return self.tumor_path is not None
