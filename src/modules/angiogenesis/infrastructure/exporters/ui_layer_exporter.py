"""Mask-layer exporter for the web UI.

Why this exporter exists:
    The web UI draws each analysis result as a toggleable layer on top of the
    microscope image (body, yolk, ROI, vessels, skeleton, tumor, contact).
    The Use Case already hands every mask to the exporter at step 7, so we
    save them here as small PNG files instead of changing the Use Case.

For every run it writes, inside `<output_dir>/<fish_id>_layers/`:
    - one 8-bit PNG per mask (255 = inside, 0 = outside)
    - `points.json` with branch points, sprout tips and tumor-directed tips
      as `[row, col]` pairs in full-resolution image pixels
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.modules.angiogenesis.application.dtos import (
    AnalysisExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.angiogenesis.application.interfaces.result_exporter import (
    ResultExporterInterface,
)


def _safe_id(fish_id: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in fish_id)


def _coords(arr: np.ndarray) -> list[list[int]]:
    pts = np.asarray(arr)
    if pts.size == 0:
        return []
    return [[int(round(r)), int(round(c))] for r, c in pts.reshape(-1, 2)]


class UiLayerExporter(ResultExporterInterface):
    """Save every analysis mask as a PNG layer plus a JSON file of key points."""

    def __init__(self, default_output_dir: Path | str | None = None) -> None:
        self._default_output_dir = (
            Path(default_output_dir) if default_output_dir is not None else None
        )

    def export(self, bundle: AnalysisExportBundleDTO) -> ExportArtifactsDTO:
        """Write mask PNGs and `points.json`; return their paths in `layer_paths`."""
        out_dir_raw = bundle.request.output_dir or self._default_output_dir
        if out_dir_raw is None:
            return ExportArtifactsDTO()

        layer_dir = Path(out_dir_raw) / f"{_safe_id(bundle.request.fish_id)}_layers"
        layer_dir.mkdir(parents=True, exist_ok=True)

        masks: dict[str, np.ndarray | None] = {
            "body": bundle.anatomy.body_mask,
            "yolk": bundle.anatomy.yolk_mask,
            "roi": bundle.roi.mask,
            "vessels_whole": bundle.vessels.whole_fish_vessel_mask,
            "vessels_roi": bundle.vessels.roi_vessel_mask,
            "skeleton": bundle.topology.skeleton_mask,
            "tumor_whole": bundle.tumor.whole_fish_tumor_mask if bundle.tumor else None,
            "tumor_roi": bundle.tumor.roi_tumor_mask if bundle.tumor else None,
            "contact": bundle.tumor_contact.overlap_mask,
        }

        paths: dict[str, Path] = {}
        for name, mask in masks.items():
            if mask is None:
                continue
            png = layer_dir / f"{name}.png"
            cv2.imwrite(str(png), np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
            paths[name] = png

        points = {
            "branch_points": _coords(bundle.topology.branch_point_coords),
            "sprout_tips": _coords(bundle.topology.sprout_endpoint_coords),
            "tumor_directed_tips": _coords(bundle.topology.tumor_directed_endpoint_coords),
        }
        points_path = layer_dir / "points.json"
        points_path.write_text(json.dumps(points), encoding="utf-8")
        paths["points"] = points_path

        return ExportArtifactsDTO(layer_paths=paths)
