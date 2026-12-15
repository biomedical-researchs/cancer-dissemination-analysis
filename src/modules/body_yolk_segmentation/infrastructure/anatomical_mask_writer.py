"""Writes one AnatomicalSegmentation to disk as PNG masks plus a QC / provenance JSON."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Dict, Optional

import numpy as np
from PIL import Image

from src.shared.contracts.anatomical_segmentation import AnatomicalSegmentation


class AnatomicalMaskWriter:
    """Files per image (all at the input resolution, pixel areas):

    <stem>_label.png                 0 background / 1 body excluding yolk / 2 yolk (uint8)
    <stem>_whole_body.png            0 / 255
    <stem>_yolk.png                  0 / 255
    <stem>_body_excluding_yolk.png   0 / 255
    <stem>_qc.json                   warnings, pixel areas, model provenance

    Each file is written to a temporary name first and then renamed.
    """

    @staticmethod
    def _save_png(array: np.ndarray, path: str) -> None:
        tmp = path + ".tmp"
        Image.fromarray(array).save(tmp, format="PNG")
        os.replace(tmp, path)

    def write(self, seg: AnatomicalSegmentation, output_dir: str, stem: Optional[str] = None) -> Dict[str, str]:
        stem = stem or os.path.splitext(os.path.basename(seg.source))[0] or "image"
        os.makedirs(output_dir, exist_ok=True)
        paths = {name: os.path.join(output_dir, f"{stem}_{name}.png")
                 for name in ("label", "whole_body", "yolk", "body_excluding_yolk")}
        self._save_png(np.asarray(seg.label_map, dtype=np.uint8), paths["label"])
        for name, mask in (("whole_body", seg.whole_body_mask), ("yolk", seg.yolk_mask),
                           ("body_excluding_yolk", seg.body_excluding_yolk_mask)):
            self._save_png(np.asarray(mask, dtype=np.uint8) * 255, paths[name])
        qc = {
            "source": seg.source,
            "height": seg.height, "width": seg.width,
            "area_px": {"whole_body": int(np.count_nonzero(seg.whole_body_mask)),
                        "yolk": int(np.count_nonzero(seg.yolk_mask)),
                        "body_excluding_yolk": int(np.count_nonzero(seg.body_excluding_yolk_mask))},
            "post_processing": "none",
            "warnings": [dataclasses.asdict(w) for w in seg.warnings],
            "has_critical_warning": seg.has_critical_warning,
            "provenance": dataclasses.asdict(seg.provenance),
        }
        paths["qc"] = os.path.join(output_dir, f"{stem}_qc.json")
        tmp = paths["qc"] + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(qc, fh, indent=2)
        os.replace(tmp, paths["qc"])
        return paths
