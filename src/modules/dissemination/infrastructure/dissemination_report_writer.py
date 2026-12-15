"""Writes overlays, heatmaps, a summary figure and JSON / CSV results of dissemination analyses."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from scipy import ndimage

from src.modules.dissemination.application.dtos.dissemination_analysis import DisseminationAnalysis
from src.modules.dissemination.domain.entities.fluorescence_detection_settings import FluorescenceDetectionSettings

# Validated categorical slots (dataviz reference palette, dark variants for use over images)
WHOLE_BODY = (0xE7, 0x66, 0x24)   # orange
YOLK = (0x00, 0xA8, 0x88)         # aqua
YOLK_FLUO = (0x33, 0x8C, 0xED)    # blue
DISS_FLUO = (0xE2, 0x4D, 0x8B)    # magenta
EXCLUDED = (0xD2, 0x8E, 0x05)     # yellow
TEXT, TEXT2 = "#191919", "#666666"

NOTES = [
    "Fluorescence clusters are 8-connected fluorescent regions; they are NOT counts of individual cancer cells.",
    "Brightfield and fluorescence images are assumed to be registered pixel for pixel; only equal size is checked.",
    "Fluorescence is measured only inside the Model 1 whole-body mask; detections outside it are excluded.",
    "Model 1 (V2) was validated on 190x1024 lateral brightfield images (held-out internal test). The fluorescence "
    "detection parameters are configurable defaults and have not been validated against manual annotation.",
]


def _outline(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3), bool), border_value=0)


def _gray(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"))
    return arr.astype(np.float64)


def _blend(rgb: np.ndarray, mask: np.ndarray, color, alpha: float) -> None:
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.asarray(color, np.float64)


class DisseminationReportWriter:
    """Per image pair (prefix ``<stem>``): ``_overlay.png`` and ``_heatmap.png`` at the input resolution,
    ``_summary.png`` (figure with legend, colour bar and the numbers), ``_fluorescence_mask.png``,
    ``_disseminated_mask.png``, ``_dissemination.json``. ``write_csv`` writes one row per image."""

    def __init__(self, label: Optional[str] = None) -> None:
        self.label = label

    @staticmethod
    def overlay(a: DisseminationAnalysis, brightfield) -> np.ndarray:
        g = _gray(brightfield)
        rgb = np.repeat(g[..., None], 3, axis=2)
        detected = np.asarray(a.detection.mask, bool)
        whole = np.asarray(a.anatomy.whole_body_mask, bool)
        _blend(rgb, detected & ~whole, EXCLUDED, 0.6)
        _blend(rgb, np.asarray(a.yolk_fluorescence, bool), YOLK_FLUO, 0.8)
        _blend(rgb, np.asarray(a.disseminated_fluorescence, bool), DISS_FLUO, 0.85)
        rgb[_outline(whole)] = WHOLE_BODY
        rgb[_outline(np.asarray(a.anatomy.yolk_mask, bool))] = YOLK
        return rgb.clip(0, 255).astype(np.uint8)

    @staticmethod
    def density(a: DisseminationAnalysis, sigma: float) -> np.ndarray:
        dens = ndimage.gaussian_filter(np.asarray(a.disseminated_fluorescence, np.float64), sigma=sigma)
        return dens / dens.max() if dens.max() > 0 else dens

    def heatmap(self, a: DisseminationAnalysis, brightfield, sigma: float) -> np.ndarray:
        g = _gray(brightfield) * 0.55
        rgb = np.repeat(g[..., None], 3, axis=2)
        dens = self.density(a, sigma)[..., None]
        rgb = (1 - dens) * rgb + dens * np.asarray(DISS_FLUO, np.float64)
        rgb[_outline(np.asarray(a.anatomy.yolk_mask, bool))] = YOLK
        rgb[_outline(np.asarray(a.anatomy.whole_body_mask, bool))] = WHOLE_BODY
        return rgb.clip(0, 255).astype(np.uint8)

    def summary_figure(self, a: DisseminationAnalysis, brightfield, settings: FluorescenceDetectionSettings,
                       path: str) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Patch

        m = a.measurement
        unit = "px" if m.pixel_size_um is None else "px"
        fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), layout="constrained")
        title = "Cancer cell dissemination analysis (Model 1 V2 anatomy + red fluorescence)"
        if self.label:
            title = f"{self.label}\n{title}"
        fig.suptitle(title, color=TEXT, fontsize=12, fontweight="bold" if self.label else "normal")

        axes[0].imshow(self.overlay(a, brightfield))
        axes[0].set_title("Anatomy and detected fluorescence", loc="left", color=TEXT, fontsize=10)
        handles = [Patch(edgecolor=np.array(WHOLE_BODY) / 255, facecolor="none", label="whole body (Model 1)"),
                   Patch(edgecolor=np.array(YOLK) / 255, facecolor="none", label="yolk sac (Model 1)"),
                   Patch(color=np.array(YOLK_FLUO) / 255, label="fluorescence in yolk sac"),
                   Patch(color=np.array(DISS_FLUO) / 255, label="disseminated fluorescence"),
                   Patch(color=np.array(EXCLUDED) / 255, label="excluded (outside body)")]
        axes[0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=5, fontsize=8,
                       frameon=False, labelcolor=TEXT)

        sig = np.asarray(a.detection.signal, np.float64)
        hi = np.percentile(sig, 99.9) if np.isfinite(sig).all() else 1.0
        axes[1].imshow(sig, cmap="gray", vmin=0, vmax=max(hi, 1e-9))
        axes[1].contour(np.asarray(a.detection.mask, float), levels=[0.5], colors=[np.array(DISS_FLUO) / 255],
                        linewidths=0.6)
        axes[1].set_title(f"Red channel after background subtraction ({settings.background}); detection threshold "
                          f"{m.threshold:.3g} ({settings.threshold})", loc="left", color=TEXT, fontsize=10)

        cmap = LinearSegmentedColormap.from_list("diss", ["#fbe3ee", "#e24d8b", "#6e1240"])
        axes[2].imshow(_gray(brightfield), cmap="gray", alpha=1.0)
        dens = self.density(a, settings.heatmap_sigma_px)
        im = axes[2].imshow(np.ma.masked_less_equal(dens, 0.01), cmap=cmap, vmin=0, vmax=1, alpha=0.85)
        axes[2].contour(np.asarray(a.anatomy.yolk_mask, float), levels=[0.5], colors=[np.array(YOLK) / 255],
                        linewidths=0.8)
        axes[2].set_title(f"Dissemination heatmap (Gaussian density of disseminated fluorescence, sigma "
                          f"{settings.heatmap_sigma_px:g} px)", loc="left", color=TEXT, fontsize=10)
        cb = fig.colorbar(im, ax=axes[2], location="right", shrink=0.9, pad=0.01)
        cb.set_label("relative density (a.u.)", color=TEXT2, fontsize=8)
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

        def f(v, fmt="{:.1f}"):
            return "n/a" if v is None else fmt.format(v)
        lines = (f"Total fluorescent area {m.total_fluorescent_area_px} {unit}²  |  yolk sac {m.yolk_fluorescent_area_px} "
                 f"{unit}²  |  disseminated {m.disseminated_fluorescent_area_px} {unit}²  |  dissemination "
                 f"{f(m.dissemination_percent)} %\n"
                 f"Distance of disseminated fluorescence to yolk sac: mean {f(m.distance_to_yolk_mean_px)}, median "
                 f"{f(m.distance_to_yolk_median_px)}, max {f(m.distance_to_yolk_max_px)} {unit}  |  fluorescent "
                 f"clusters {m.cluster_count} (yolk {m.yolk_cluster_count}, disseminated {m.disseminated_cluster_count})"
                 f"\nPixel units (no verified calibration). Clusters are connected fluorescent regions, not cell counts.")
        fig.text(0.01, -0.01, lines, ha="left", va="top", fontsize=8.5, color=TEXT, linespacing=1.5)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    @staticmethod
    def _save(arr: np.ndarray, path: str) -> None:
        tmp = path + ".tmp"
        Image.fromarray(arr).save(tmp, format="PNG")
        os.replace(tmp, path)

    def write(self, a: DisseminationAnalysis, brightfield, settings: FluorescenceDetectionSettings, output_dir: str,
              stem: Optional[str] = None) -> Dict[str, str]:
        stem = stem or os.path.splitext(os.path.basename(a.brightfield_path))[0] or "image"
        os.makedirs(output_dir, exist_ok=True)
        p = {k: os.path.join(output_dir, f"{stem}_{k}.png")
             for k in ("overlay", "heatmap", "summary", "fluorescence_mask", "disseminated_mask")}
        self._save(self.overlay(a, brightfield), p["overlay"])
        self._save(self.heatmap(a, brightfield, settings.heatmap_sigma_px), p["heatmap"])
        self._save(np.asarray(a.fluorescence_in_body, np.uint8) * 255, p["fluorescence_mask"])
        self._save(np.asarray(a.disseminated_fluorescence, np.uint8) * 255, p["disseminated_mask"])
        self.summary_figure(a, brightfield, settings, p["summary"])
        p["json"] = os.path.join(output_dir, f"{stem}_dissemination.json")
        record = {
            "label": self.label,
            "brightfield": a.brightfield_path, "fluorescence": a.fluorescence_path,
            "image_size": {"height": a.anatomy.height, "width": a.anatomy.width},
            "measurement": a.measurement.as_dict(),
            "warnings": [dataclasses.asdict(w) for w in a.warnings],
            "settings": settings.as_dict(),
            "model": dataclasses.asdict(a.anatomy.provenance),
            "notes": NOTES,
            "outputs": {k: os.path.basename(v) for k, v in p.items() if k != "json"},
        }
        with open(p["json"] + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        os.replace(p["json"] + ".tmp", p["json"])
        return p

    def csv_row(self, a: DisseminationAnalysis, stem: str) -> Dict[str, object]:
        row: Dict[str, object] = {"image": stem, "label": self.label or "", "brightfield": a.brightfield_path,
                                  "fluorescence": a.fluorescence_path}
        row.update(a.measurement.as_dict())
        row["warnings"] = ";".join(w.code for w in a.warnings)
        row["model_checkpoint_sha256"] = a.anatomy.provenance.checkpoint_sha256
        return row

    @staticmethod
    def write_csv(rows: List[Dict[str, object]], path: str) -> None:
        if not rows:
            return
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
