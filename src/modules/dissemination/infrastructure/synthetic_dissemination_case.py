"""Deterministic SYNTHETIC brightfield + red-fluorescence pair for demonstrating the pipeline.

The images are drawn shapes, not biological data. Every output file name starts with
``SYNTHETIC_`` and the accompanying JSON lists the planted fluorescence spots.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
from PIL import Image

H, W = 190, 1024


def _ellipse(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


class SyntheticDisseminationCase:
    """A larva-like body with a darker yolk sac; in the red channel one large mass inside the yolk
    sac, several small spots in the trunk at increasing distance, and one spot outside the larva."""

    BODY = (95, 540, 30, 420)
    YOLK = (102, 300, 24, 85)
    YOLK_MASS = (102, 300, 12, 30)
    SPOTS = ((95, 450, 4), (92, 560, 3), (98, 680, 3), (90, 800, 4), (96, 880, 2))
    OUTSIDE = (20, 900, 4)

    def write(self, output_dir: str, seed: int = 20261215) -> Dict[str, str]:
        rng = np.random.default_rng(seed)
        body, yolk = _ellipse(*self.BODY), _ellipse(*self.YOLK)
        bf = np.full((H, W), 205.0)
        bf[body] = 130.0
        bf[yolk] = 88.0
        bf = np.clip(bf + rng.normal(0, 5, bf.shape), 0, 255).astype(np.uint8)

        red = np.full((H, W), 12.0)
        red[body] += 6.0                                         # weak tissue autofluorescence
        red[_ellipse(*self.YOLK_MASS)] += 150.0
        for cy, cx, r in self.SPOTS + (self.OUTSIDE,):
            red[_ellipse(cy, cx, r, r)] += 110.0
        red = np.clip(red + rng.normal(0, 2.0, red.shape), 0, 255).astype(np.uint8)

        os.makedirs(output_dir, exist_ok=True)
        paths = {"brightfield": os.path.join(output_dir, "SYNTHETIC_larva_brightfield.png"),
                 "fluorescence": os.path.join(output_dir, "SYNTHETIC_larva_red.png"),
                 "truth": os.path.join(output_dir, "SYNTHETIC_larva_ground_truth.json")}
        Image.fromarray(bf).save(paths["brightfield"])
        Image.fromarray(red).save(paths["fluorescence"])
        json.dump({"label": "SYNTHETIC DEMONSTRATION - drawn shapes, not biological data", "seed": seed,
                   "image_size": [H, W], "body_ellipse_cy_cx_ry_rx": self.BODY,
                   "yolk_ellipse_cy_cx_ry_rx": self.YOLK, "yolk_mass_ellipse": self.YOLK_MASS,
                   "trunk_spots_cy_cx_r": self.SPOTS, "outside_body_spot_cy_cx_r": self.OUTSIDE},
                  open(paths["truth"], "w"), indent=2)
        return paths
