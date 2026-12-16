"""Mask-layer exporter for the web UI (dissemination).

Writes, inside `<output_dir>/<fish_id>_dissemination_layers/`:
    - body.png, yolk.png, primary_zone.png, tumor.png, primary_tumor.png,
      disseminated.png  (8-bit, 255 = inside)
    - foci.json: injection center and every focus (centroid, area, distance),
      in full-resolution `[row, col]` pixels
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.modules.dissemination.application.dtos import (
    DisseminationExportBundleDTO,
    ExportArtifactsDTO,
)
from src.modules.dissemination.application.interfaces.result_exporter import (
    DisseminationResultExporterInterface,
)


def _safe_id(fish_id: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in fish_id)


class UiLayerExporter(DisseminationResultExporterInterface):
    """Save dissemination masks as PNG layers and the foci as JSON."""

    def __init__(self, default_output_dir: Path | str | None = None) -> None:
        self._default_output_dir = Path(default_output_dir) if default_output_dir else None

    def export(self, bundle: DisseminationExportBundleDTO) -> ExportArtifactsDTO:
        out_raw = bundle.request.output_dir or self._default_output_dir
        if out_raw is None:
            return ExportArtifactsDTO()
        layer_dir = Path(out_raw) / f"{_safe_id(bundle.request.fish_id)}_dissemination_layers"
        layer_dir.mkdir(parents=True, exist_ok=True)

        res = bundle.result
        masks = {
            "body": bundle.anatomy.body_mask,
            "yolk": bundle.anatomy.yolk_mask,
            "primary_zone": bundle.primary_zone.mask,
            "tumor": bundle.tumor_mask,
            "primary_tumor": res.primary_tumor_mask,
            "disseminated": res.disseminated_mask,
        }
        paths: dict[str, Path] = {}
        for name, mask in masks.items():
            p = layer_dir / f"{name}.png"
            cv2.imwrite(str(p), np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
            paths[name] = p

        foci = {
            "injection_center": list(res.injection_center_rc) if res.injection_center_rc else None,
            "injection_center_source": res.injection_center_source,
            "foci": [
                {"row": f.centroid_rc[0], "col": f.centroid_rc[1], "area_px": f.area_px,
                 "distance_px": f.distance_px}
                for f in res.foci
            ],
        }
        fp = layer_dir / "foci.json"
        fp.write_text(json.dumps(foci), encoding="utf-8")
        paths["foci"] = fp
        return ExportArtifactsDTO(layer_paths=paths)
