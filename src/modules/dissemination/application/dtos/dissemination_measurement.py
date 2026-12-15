"""Numbers of one dissemination analysis (areas in px, distances in px unless calibrated)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class DisseminationMeasurement:
    """Fluorescence is counted only inside the whole-body mask.

    total = yolk + disseminated (fluorescent pixels in the yolk sac / in the body outside it).
    dissemination_percent = 100 x disseminated / total (None when total is 0).
    Distances: Euclidean distance from each disseminated fluorescent pixel to the nearest
    yolk-sac pixel (pixel centres; an adjacent pixel is 1 px). None without disseminated
    pixels or without a yolk-sac mask.
    Clusters: 8-connected regions of fluorescence. A cluster is not a cell: it may be part of
    a cell, one cell or many cells. A cluster crossing the yolk boundary counts once in
    cluster_count and once in each of yolk_cluster_count and disseminated_cluster_count.
    """

    total_fluorescent_area_px: int
    yolk_fluorescent_area_px: int
    disseminated_fluorescent_area_px: int
    dissemination_percent: Optional[float]
    distance_to_yolk_mean_px: Optional[float]
    distance_to_yolk_median_px: Optional[float]
    distance_to_yolk_max_px: Optional[float]
    cluster_count: int
    yolk_cluster_count: int
    disseminated_cluster_count: int
    excluded_outside_body_px: int
    whole_body_area_px: int
    yolk_area_px: int
    threshold: float
    background_level: float
    pixel_size_um: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        data: Dict[str, object] = asdict(self)
        s = self.pixel_size_um
        for key in list(data):
            if key.endswith("_area_px") or key == "excluded_outside_body_px":
                data[key.replace("_px", "_um2")] = None if s is None else data[key] * s * s
            elif key.startswith("distance_to_yolk_"):
                data[key.replace("_px", "_um")] = None if s is None or data[key] is None else data[key] * s
        data["distance_unit"] = "pixel" if s is None else f"pixel and micrometre ({s} um/px)"
        return data
