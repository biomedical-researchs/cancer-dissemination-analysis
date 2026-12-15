"""One prepared sample as listed in a split manifest."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SplitSample:
    """Identity and leakage-relevant attributes of one image in a split.

    Empty strings mean "unknown" and are ignored by grouping checks.
    """

    stem: str
    split: str
    group_id: str = ""
    fish_key: str = ""
    experiment: str = ""
    date_iso: str = ""
    source_image_sha256: str = ""
    image_sha256: str = ""
    mask_sha256: str = ""
